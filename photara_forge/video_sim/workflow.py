"""Resumable, immutable video simulation stages with explicit evidence handoffs."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .config import load_config
from .io import artifact_hashes, read_json, sha256, write_json
from .recording import MissingEvidence, prepare_reference

STAGES = ("reference", "geometry", "planning", "alignment", "physics", "retarget", "bake", "validation", "render", "acceptance")


def inputs(c):
    paths = [c["scene_blend"]]
    paths += c.get("evidence", [])
    paths += [b["collision"]["mesh_path"] for b in c.get("bodies", []) if b.get("collision", {}).get("mesh_path")]
    paths += [b["visual_mesh"] for b in c.get("bodies", []) if b.get("visual_mesh")]
    paths += [c[k] for k in ("urdf", "calibration") if c.get(k)]
    paths += [c[s][k] for s, k in [("recording", "joint_states"), ("base_motion", "path"), ("trajectory", "path"),
                                 ("planning", "warm_start_path")]
              if c.get(s, {}).get(k)]
    for camera in c.get("cameras", []):
        paths += [camera[k] for k in ("timestamps", "video") if camera.get(k)]
    result = {}
    for path in paths:
        if not Path(path).is_file():
            raise MissingEvidence(f"Input does not exist: {path}")
        result[path] = sha256(path)
    return result


def run_process(argv, directory, c, *, blender=False):
    from photara_forge.blender_backend.executor import find_blender_executable
    if blender:
        executable = find_blender_executable(c.get("runtime", {}).get("blender"))
        if not executable:
            raise MissingEvidence("Configure runtime.blender or BLENDER_BIN")
        argv = [executable, "-b", "--disable-autoexec", "-t", str(c.get("runtime", {}).get("threads", 8)),
                "--log", "cycles", "--log-level", "debug", "--python-exit-code", "1", "--python",
                str(Path(__file__).with_name("blender_worker.py")), "--", *argv]
    env = os.environ.copy()
    package_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = package_root + os.pathsep + env.get("PYTHONPATH", "")
    log = Path(directory) / "process.log"
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, env=env,
                                 timeout=c.get("runtime", {}).get("timeout_s", 86400), check=False)
    tail = log.read_text(encoding="utf-8", errors="replace")
    if process.returncode or "PHOTARA_VIDEO_SIM_DONE" not in tail:
        raise RuntimeError(f"Worker failed ({process.returncode}); inspect {log}\n{tail[-2000:]}")
    return log


class VideoSimulation:
    def __init__(self, config, out):
        self.c = config
        self.out = Path(out).resolve()
        self.context = {}

    def blender_job(self, action, directory, blend, **paths):
        config = copy.deepcopy(self.c)
        if config.get("urdf"):
            from .kinematics import RobotModel
            robot = RobotModel(config["urdf"])
            config["_robot_model"] = {"joints": robot.serialized(), "root": robot.root}
        job = {"action": action, "config": config, "blend": str(blend), "out": str(directory),
               **{k: str(v) for k, v in paths.items()}}
        write_json(directory / "job.json", job)
        run_process(["--job", str(directory / "job.json")], directory, config, blender=True)
        return read_json(directory / "worker_result.json")

    def execute(self, stage, directory):
        context, c = self.context, self.c
        if stage == "reference":
            return prepare_reference(c, directory)
        if stage == "geometry":
            from .geometry import create_collision
            result = self.blender_job("extract", directory, c["scene_blend"], reference=context["reference"])
            result["collision"] = create_collision(c, directory)
            return result
        if stage == "planning":
            from .planning import plan
            return plan(c, context["reference"], context["geometry"], directory)
        if stage == "alignment":
            from .alignment import check_plan
            return check_plan(c, context["geometry"], context["planning"], directory)
        if stage == "physics":
            resolved = directory / "config.json"
            write_json(resolved, c)
            python = c.get("runtime", {}).get("physics_python", sys.executable)
            run_process([python, "-m", "photara_forge.video_sim.physics", "--config", str(resolved),
                         "--geometry", str(context["geometry"]), "--plan", str(context["planning"]),
                         "--out", str(directory)], directory, c)
            return read_json(directory / "physics.json")
        if stage == "retarget":
            from .planning import body_transforms, solve_ik
            from .kinematics import RobotModel
            source = np.load(context["planning"] / "trajectory.npz")
            simulation = np.load(context["physics"] / "simulation.npz")
            geometry = read_json(context["geometry"] / "geometry.json")
            names, q, roots = source["joint_names"], source["q"], source["roots"]
            tasks = c.get("planning", {}).get("tasks", [])
            solved, reports = solve_ik(c, geometry, names, q, roots, simulation["body_transforms"], tasks)
            if len(names):
                actual = body_transforms(c, RobotModel(c["urdf"]), names, solved, roots, geometry)
                for k, body in enumerate(c["bodies"]):
                    if body.get("robot_link") and body["role"] == "kinematic":
                        if np.max(abs(actual[:, k]-simulation["body_transforms"][:, k])) > c.get("acceptance", {}).get("max_bake_matrix_error", .002):
                            raise ValueError("Physics moved a robot effector: add a bounded IK task before baking")
            np.savez_compressed(directory / "baked_trajectory.npz", times=source["times"], joint_names=names, q=solved, roots=roots)
            result = {"status": "passed", "ik": reports}
            write_json(directory / "retarget.json", result)
            return result
        if stage == "bake":
            source = c["scene_blend"] if c.get("delivery", {}).get("in_memory") else context["geometry"] / "prepared.blend"
            return self.blender_job("bake", directory, source,
                                    geometry=context["geometry"], plan=context["retarget"], physics=context["physics"],
                                    reference=context["reference"])
        if stage in {"validation", "render"}:
            source = context["bake"] / "scene.blend"
            bake_inputs = {}
            if c.get("delivery", {}).get("in_memory"):
                source = c["scene_blend"]
                bake_inputs = {"geometry": context["geometry"], "plan": context["retarget"],
                               "physics": context["physics"], "reference": context["reference"]}
        if stage == "validation":
            from .validation import validate_physics
            physics = validate_physics(c, context["geometry"], context["physics"], directory)
            geometry = self.blender_job("geometry_check", directory, source, **bake_inputs)
            return {"status": "passed" if physics["status"] == geometry["status"] == "passed" else "needs_review",
                    "physics": physics, "geometry": geometry}
        if stage == "render":
            from .render import verify_temporal_log
            bake_inputs.setdefault("reference", context["reference"])
            result = self.blender_job("render", directory, source, **bake_inputs)
            frames = read_json(context["reference"] / "reference.json")["frames"]
            result["temporal_receipts"] = verify_temporal_log(directory / "process.log", [v["camera"] for v in result["videos"]], frames)
            from .comparison import make_comparisons
            result["comparisons"] = make_comparisons(c, context["reference"], directory, result)
            write_json(directory / "render.json", result)
            return result
        if stage == "acceptance":
            from .validation import validate_visual_review
            dependencies = {name: artifact_hashes(folder) for name, folder in context.items()}
            return validate_visual_review(c, directory, dependencies=dependencies)
        raise ValueError(stage)


def run_video_sim(config_path, out, *, resume=False, retry_from=None, until=None):
    c = load_config(config_path)
    if until is not None and until not in STAGES or retry_from is not None and retry_from not in STAGES:
        raise ValueError("Unknown video-sim stage")
    out = Path(out).resolve()
    path = out / "workflow.json"
    # Review responses are mutable handoffs, not task-input changes. Their
    # dependency hashes are checked by the acceptance stage itself.
    fingerprint_config = copy.deepcopy(c)
    fingerprint_config.pop("visual_review", None)
    try:
        provenance = inputs(c)
    except MissingEvidence as error:
        return {"status": "awaiting_evidence", "reason": str(error)}
    if path.exists():
        if not resume:
            raise ValueError("Run exists; use --resume or a new --out")
        state = read_json(path)
        if state["config"] != fingerprint_config or state["inputs"] != provenance:
            raise ValueError("Inputs/config changed; create a new run")
    else:
        if resume or retry_from:
            raise ValueError("Cannot resume/retry a missing run")
        if out.exists() and any(out.iterdir()):
            raise ValueError("New run directory must be empty")
        out.mkdir(parents=True, exist_ok=True)
        state = {"version": 1, "config": fingerprint_config, "inputs": provenance, "stages": {}, "history": [], "status": "running"}
    # Verify ALL passed artifacts before retry invalidation, including historical
    # source images, so --retry-from cannot hide tampering with checkpoints.
    for name, record in state["stages"].items():
        if record["status"] == "passed":
            directory = Path(record["directory"])
            if artifact_hashes(directory) != record["hashes"]:
                raise ValueError(f"Passed {name} checkpoint modified")
            if name == "reference":
                for source, digest in record["result"]["reference_hashes"].items():
                    if not Path(source).is_file() or sha256(source) != digest:
                        raise ValueError(f"Reference source changed: {source}")
    if retry_from:
        for name in STAGES[STAGES.index(retry_from):]:
            if name in state["stages"]:
                state["history"].append({"stage": name, **state["stages"].pop(name)})
    runner = VideoSimulation(c, out)
    for name in STAGES:
        record = state["stages"].get(name)
        if record and record["status"] == "passed":
            runner.context[name] = Path(record["directory"])
            if name == until:
                break
            continue
        parent = out / name
        attempt = 0
        while (parent / f"attempt_{attempt:03d}").exists():
            attempt += 1
        directory = parent / f"attempt_{attempt:03d}"
        directory.mkdir(parents=True)
        if record:
            state["history"].append({"stage": name, **record})
        state["current_stage"] = name
        state["status"] = "running"
        write_json(path, state)
        try:
            result = runner.execute(name, directory)
        except MissingEvidence as error:
            result = {"status": "awaiting_evidence", "reason": str(error)}
            write_json(directory / "request.json", {"task": "supply_video_sim_evidence", "stage": name,
                       "reason": str(error), "config": c, "no_fallback": "Do not fabricate calibration, metric scale or unobserved robot motion"})
        except Exception as error:
            result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        write_json(directory / "stage.json", result)
        record = {"status": result["status"], "directory": str(directory), "result": result,
                  "hashes": artifact_hashes(directory)}
        state["stages"][name] = record
        state["status"] = result["status"]
        write_json(path, state)
        if result["status"] != "passed":
            return {"status": state["status"], "stage": name, "result": result, "workflow": str(path)}
        runner.context[name] = directory
        if name == until:
            break
    complete = all(state["stages"].get(name, {}).get("status") == "passed" for name in STAGES)
    state["status"] = "passed" if complete else "checkpointed"
    write_json(path, state)
    return {"status": state["status"], "workflow": str(path),
            "scene": str(runner.context["bake"] / "scene.blend") if "bake" in runner.context and not c.get("delivery", {}).get("in_memory") else None,
            "render": state["stages"].get("render", {}).get("result"),
            "acceptance": "passed" if complete else "pending"}
