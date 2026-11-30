"""Blender subprocess entry point. No scene-specific names or local drive paths."""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def bootstrap():
    # Blender needs only numpy; scipy/physics work stays in the host processes.
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)


bootstrap()
from photara_forge.video_sim.io import read_json, write_json


def mesh_data(obj):
    import bpy
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.vertices.foreach_get("co", vertices.ravel())
        mesh.loop_triangles.foreach_get("vertices", faces.ravel())
        if len(vertices) < 4 or len(faces) < 4 or not np.isfinite(vertices).all():
            raise ValueError(f"Body {obj.name} needs a finite nonempty volumetric mesh")
        return vertices, faces
    finally:
        evaluated.to_mesh_clear()


def apply_visual_meshes(c):
    import bpy

    for body in c["bodies"]:
        if not body.get("visual_mesh"):
            continue
        obj = bpy.data.objects[body["object"]]
        root = bpy.data.objects[body.get("animation_root", obj.name)]
        for child in root.children_recursive:
            if child != obj and child.type == "MESH":
                child.hide_render = child.hide_viewport = True
        with np.load(body["visual_mesh"]) as asset:
            mesh = bpy.data.meshes.new(Path(body["visual_mesh"]).stem)
            mesh.from_pydata(asset["vertices"].tolist(), [], asset["faces"].tolist())
            mesh.update()
            for color in asset["colors"]:
                material = bpy.data.materials.new(f"{mesh.name} surface")
                material.diffuse_color = (*color, 1)
                material.use_nodes = True
                shader = material.node_tree.nodes.get("Principled BSDF")
                shader.inputs["Base Color"].default_value = material.diffuse_color
                shader.inputs["Roughness"].default_value = 0.44
                mesh.materials.append(material)
            mesh.polygons.foreach_set("material_index", asset["material_indices"])
            mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
        obj.data = mesh


def extract(c, reference_dir, directory, *, save_blend=True):
    import bpy
    from mathutils import Matrix
    # serialized origins are prepared in host Python, avoiding scipy in Blender.
    robot = c.get("_robot_model")
    names = c.get("robot", {}).get("links", {})
    prefix = c.get("robot", {}).get("link_prefix", "G1::")
    reference = np.load(Path(reference_dir) / "recording.npz")
    scene = bpy.context.scene
    scene.frame_set(int(c.get("scene_reference_frame", 1)))
    apply_visual_meshes(c)
    if len(reference["joint_names"]):
        values = dict(zip(reference["joint_names"].tolist(), reference["q"][0]))
        for joint in robot["joints"]:
            obj = bpy.data.objects.get(names.get(joint["child"], prefix+joint["child"]))
            if obj is None:
                raise ValueError(f"Missing URDF link object {joint['child']}")
            value = joint_value(joint["name"], values, robot)
            obj.matrix_basis = Matrix(joint_basis(joint, value).tolist())
        root = bpy.data.objects[c["robot"]["root_object"]]
        root.matrix_world = Matrix(reference["roots"][0].tolist())
        if not np.allclose(root.scale[:], [1, 1, 1], atol=1e-5):
            raise ValueError("Robot root must use URDF metric scale without scale distortion")
    bpy.context.view_layer.update()
    geometry = {}
    free_roots = set()
    robot_objects = {names.get(j["child"], prefix+j["child"]) for j in robot["joints"]} if robot else set()
    if c.get("robot", {}).get("root_object"):
        robot_objects.add(c["robot"]["root_object"])
    for body in c["bodies"]:
        obj = bpy.data.objects.get(body["object"])
        if obj is None or obj.type != "MESH":
            raise ValueError(f"Body object is missing/not a mesh: {body['object']}")
        if body["role"] == "free":
            animation_root = body.get("animation_root", obj.name)
            root = bpy.data.objects.get(animation_root)
            if root is None or animation_root in free_roots or animation_root in robot_objects:
                raise ValueError("Free-body animation roots must exist, be unique and exclude the robot hierarchy")
            ancestor = obj
            while ancestor is not None and ancestor != root:
                ancestor = ancestor.parent
            if ancestor is None:
                raise ValueError("animation_root must be the free body object or its ancestor")
            free_roots.add(animation_root)
        vertices, faces = mesh_data(obj)
        world = np.array(obj.matrix_world)
        record = {"object": obj.name, "matrix": world.tolist(), "vertices": vertices.tolist(), "faces": faces.tolist(),
                  "visual_mesh_sha256": hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()}
        events = c.get("grasp_constraints", []) + c.get("contact_grasps", [])
        surfaces = {e["alignment"]["target_surface_object"] for e in events
                    if e.get("body") == body["id"] and e.get("alignment", {}).get("target_surface_object")}
        for name in sorted(surfaces):
            surface = bpy.data.objects.get(name)
            assembly = bpy.data.objects[body.get("animation_root", obj.name)]
            if surface is None or surface.type != "MESH" or (surface != assembly and surface not in assembly.children_recursive):
                raise ValueError(f"Contact surface {name} must belong to the grasped assembly")
            local_vertices, _ = mesh_data(surface)
            body_from_surface = np.linalg.solve(world, np.array(surface.matrix_world))
            body_vertices = local_vertices @ body_from_surface[:3, :3].T + body_from_surface[:3, 3]
            record.setdefault("contact_surfaces", {})[name] = body_vertices.tolist()
        if body.get("robot_link"):
            link = bpy.data.objects[names.get(body["robot_link"], prefix+body["robot_link"])]
            relative = np.linalg.solve(np.array(link.matrix_world), world)
            record["link_to_object"] = relative.tolist()
        geometry[body["id"]] = record
    # Full visual support morphology must be reviewed separately; not inferred
    # from a passing AABB contact or a chosen collision proxy.
    write_json(Path(directory) / "geometry.json", {"status": "passed", "bodies": geometry,
               "units": "m", "scope": "Evaluated scene meshes; no mesh edits", "support_declarations": c.get("supports", [])})
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(directory) / "prepared.blend"), compress=True)
    return {"status": "passed", "bodies": len(geometry)}


def joint_value(name, values, robot, resolving=None):
    resolving = set() if resolving is None else resolving
    if name in resolving:
        raise ValueError("Cyclic mimic")
    joint = next(j for j in robot["joints"] if j["name"] == name)
    if joint.get("mimic"):
        resolving.add(name)
        source, multiplier, offset = joint["mimic"]
        return joint_value(source, values, robot, resolving) * multiplier + offset
    return 0. if joint["kind"] == "fixed" else float(values[name])


def joint_basis(joint, value):
    from mathutils import Quaternion, Vector
    motion = np.eye(4)
    axis = np.array(joint["axis"])
    if joint["kind"] == "prismatic":
        motion[:3, 3] = axis*value
    elif joint["kind"] in {"revolute", "continuous"}:
        motion[:3, :3] = np.array(Quaternion(Vector(axis), value).to_matrix())
    return np.array(joint["origin"]) @ motion


def linear_keys(obj):
    animation = obj.animation_data
    if not animation or not animation.action:
        return
    action = animation.action
    if hasattr(action, "fcurves"):
        curves = list(action.fcurves)
    else:
        curves = []
        for layer in action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(animation.action_slot)
                if bag:
                    curves.extend(bag.fcurves)
    for curve in curves:
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"


def key_transform(obj, transform, frame, *, world=False):
    from mathutils import Matrix
    obj.rotation_mode = "QUATERNION"
    if world:
        obj.matrix_world = Matrix(transform.tolist())
    else:
        obj.matrix_basis = Matrix(transform.tolist())
    for prop in ("location", "rotation_quaternion", "scale"):
        obj.keyframe_insert(prop, frame=frame)


def bake(c, geometry_dir, plan_dir, physics_dir, directory, reference_dir=None, *, save_blend=True):
    import bpy
    from mathutils import Matrix
    geometry = read_json(Path(geometry_dir) / "geometry.json")
    plan = np.load(Path(plan_dir) / "baked_trajectory.npz")
    simulation = np.load(Path(physics_dir) / "simulation.npz")
    robot = c.get("_robot_model")
    links = c.get("robot", {}).get("links", {})
    prefix = c.get("robot", {}).get("link_prefix", "G1::")
    ids = simulation["body_ids"].tolist()
    targets = simulation["body_transforms"].copy()
    # Blender object transforms cannot represent the simulator's transient
    # affine shear. Physics validation checks the original affine strain.
    for body in c["bodies"]:
        if body["role"] in {"slider", "free"}:
            matrices = targets[:, ids.index(body["id"]), :3, :3]
            initial = matrices[0].copy()
            u, _, vh = np.linalg.svd(matrices @ np.linalg.inv(initial))
            if np.any(np.linalg.det(u @ vh) <= 0):
                raise ValueError(f"Simulation produced a reflected transform for {body['id']}")
            matrices[:] = u @ vh @ initial
    # Clear inherited keyframes on controlled objects so stale curves cannot
    # leak into the new action. Unrelated room animations remain untouched.
    controlled = [bpy.data.objects[b["object"]] for b in c["bodies"] if b["role"] in {"free", "slider", "kinematic"}]
    if len(plan["joint_names"]):
        root = bpy.data.objects[c["robot"]["root_object"]]
        controlled += [root] + [bpy.data.objects[links.get(j["child"], prefix+j["child"])] for j in robot["joints"]]
    # Explicit frame-driven objects avoid parenting artifacts in prepared-trajectory mode.
    for obj in set(controlled):
        obj.animation_data_clear()
    free_offsets = {}
    for body in c["bodies"]:
        if body["role"] == "free":
            root = bpy.data.objects.get(body.get("animation_root", body["object"]))
            if root is None:
                raise ValueError("Missing free body animation_root")
            root.animation_data_clear()
            # Initial authored grasps may parent a prop to the hand. The free
            # rollout must bake in world space without counter-animating that
            # parent or inheriting its nonlinear motion between frames.
            world = root.matrix_world.copy()
            root.parent = None
            root.matrix_world = world
            bpy.context.view_layer.update()
            evidence = geometry["bodies"][body["id"]]
            authored = np.array(evidence.get("authored_matrix", evidence["matrix"]))
            free_offsets[body["id"]] = (root, np.linalg.solve(authored, np.array(root.matrix_world)))
    s = bpy.context.scene
    worst = {"error": 0., "body": None, "frame": None}
    for i in range(len(simulation["times"])):
        s.frame_set(i+1)
        if len(plan["joint_names"]):
            key_transform(bpy.data.objects[c["robot"]["root_object"]], plan["roots"][i], i+1, world=True)
            values = dict(zip(plan["joint_names"].tolist(), plan["q"][i]))
            for joint in robot["joints"]:
                obj = bpy.data.objects[links.get(joint["child"], prefix+joint["child"])]
                key_transform(obj, joint_basis(joint, joint_value(joint["name"], values, robot)), i+1)
        bpy.context.view_layer.update()
        for body in c["bodies"]:
            k = ids.index(body["id"])
            target = targets[i, k]
            obj = bpy.data.objects[body["object"]]
            if body["role"] == "free":
                animated, offset = free_offsets[body["id"]]
                key_transform(animated, target @ offset, i+1, world=True)
            elif body["role"] == "slider":
                # Move the URDF slider LINK, preserving the complete finger assembly.
                if body.get("robot_link"):
                    link = bpy.data.objects[links.get(body["robot_link"], prefix+body["robot_link"])]
                    key_transform(link, target @ np.linalg.inv(np.array(geometry["bodies"][body["id"]]["link_to_object"])), i+1, world=True)
                else:
                    key_transform(obj, target, i+1, world=True)
            elif body["role"] == "kinematic" and not body.get("robot_link"):
                key_transform(obj, target, i+1, world=True)
        bpy.context.view_layer.update()
        for body in c["bodies"]:
            if body["role"] in {"kinematic", "slider", "free"}:
                actual = np.array(bpy.data.objects[body["object"]].matrix_world)
                error = float(np.max(abs(actual-targets[i, ids.index(body["id"])])))
                if error > worst["error"]:
                    worst = {"error": error, "body": body["id"], "frame": i+1}
    for obj in set(controlled + [root for root, _ in free_offsets.values()]):
        linear_keys(obj)
    limit = c.get("acceptance", {}).get("max_bake_matrix_error", 2e-3)
    if worst["error"] > limit:
        write_json(Path(directory) / "bake.json", {"status": "failed", "worst_matrix_error": worst, "limit": limit})
        raise ValueError(f"Baked hierarchy does not reproduce simulation: {worst['body']} at frame {worst['frame']}, "
                         f"matrix error {worst['error']:.6g} exceeds {limit:.6g}")
    s.frame_start, s.frame_end, s.render.fps = 1, len(simulation["times"]), int(c["timeline"]["fps"])
    s.render.fps_base = 1.
    s.frame_set(1)
    text = bpy.data.texts.get("Photara_Video_Sim") or bpy.data.texts.new("Photara_Video_Sim")
    text.from_string(json.dumps({"config": c, "status": "baked; physical and visual acceptance pending"}, indent=2))
    if c.get("delivery", {}).get("pack_simulation", True):
        text = bpy.data.texts.get("Photara_Video_Sim_Data") or bpy.data.texts.new("Photara_Video_Sim_Data")
        text.from_string(base64.encodebytes((Path(physics_dir) / "simulation.npz").read_bytes()).decode())
    if reference_dir is not None:
        for camera in c.get("cameras", []):
            configure_camera(c, camera["id"], reference_dir)
        if c.get("cameras"):
            configure_camera(c, c["timeline"]["reference_camera"], reference_dir)
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(directory) / "scene.blend"), compress=True)
    result = {"status": "passed", "max_matrix_error": worst["error"], "worst_matrix_error": worst, "frames": s.frame_end}
    write_json(Path(directory) / "bake.json", result)
    return result


def configure_camera(c, camera_id, reference_dir):
    import bpy
    from mathutils import Matrix
    reference = read_json(Path(reference_dir) / "reference.json")
    spec = reference["cameras"][camera_id]
    s = bpy.context.scene
    obj = bpy.data.objects.get(spec.get("object", "Robot_"+camera_id))
    if obj is None or obj.type != "CAMERA":
        raise ValueError(f"Missing Blender camera: {camera_id}")
    # Existing calibrated camera transforms can be retained, including reviewed
    # mount corrections; otherwise bind the explicit OpenCV extrinsic to its link.
    if not spec.get("preserve_scene_mount", False):
        prefix = c.get("robot", {}).get("link_prefix", "G1::")
        parent = bpy.data.objects[c.get("robot", {}).get("links", {}).get(spec["parent_link"], prefix+spec["parent_link"])]
        obj.parent = parent
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = Matrix((np.array(spec["T_link_optical"]) @ np.diag([1, -1, -1, 1])).tolist())
    K = np.array(spec["K"])
    W, H = spec["image_size"]
    aspect = K[0, 0]/K[1, 1]
    s.camera = obj
    s.render.resolution_x, s.render.resolution_y = W, H
    s.render.resolution_percentage = 100
    s.render.pixel_aspect_x, s.render.pixel_aspect_y = 1, aspect
    obj.data.type = "PERSP"
    obj.data.sensor_fit = "HORIZONTAL"
    obj.data.lens = K[0, 0]*obj.data.sensor_width/W
    obj.data.shift_x = (W/2-K[0, 2])/W
    obj.data.shift_y = (K[1, 2]-H/2)*aspect/W
    return spec


def geometry_check(c, directory):
    import bpy
    from photara_forge.video_sim.validation import oriented_support_bounds, triangle_box_intersections
    s = bpy.context.scene
    bodies = {b["id"]: b for b in c["bodies"]}
    pairs = c.get("acceptance", {}).get("clearance_pairs", [])
    violations = []
    static_meshes = {}
    for pair in pairs:
        for body in (pair["body"], pair["support"]):
            obj = bpy.data.objects[bodies[body]["object"]]
            if obj.name not in static_meshes and not obj.modifiers and obj.data.shape_keys is None:
                static_meshes[obj.name] = mesh_data(obj)
    rate = int(c.get("acceptance", {}).get("subframes", 4))
    support_boxes = {}
    for pair in pairs:
        obj = bpy.data.objects[bodies[pair["support"]]["object"]]
        if obj.name in static_meshes and obj.name not in support_boxes:
            support_boxes[obj.name] = oriented_support_bounds(static_meshes[obj.name][0])
    for sample in range((s.frame_end-1)*rate+1):
        frame = 1+sample/rate
        s.frame_set(int(frame), subframe=frame-int(frame))
        bpy.context.view_layer.update()
        for pair in pairs:
            moving = bpy.data.objects[bodies[pair["body"]]["object"]]
            support = bpy.data.objects[bodies[pair["support"]]["object"]]
            v, f = static_meshes[moving.name] if moving.name in static_meshes else mesh_data(moving)
            sv, _ = static_meshes[support.name] if support.name in static_meshes else mesh_data(support)
            M, SM = np.array(moving.matrix_world), np.array(support.matrix_world)
            local = np.linalg.solve(SM, M)
            box = support_boxes.get(support.name)
            axes, low, high = box if box is not None else oriented_support_bounds(sv)
            transform = axes @ local
            points = v @ transform[:3, :3].T + transform[:3, 3]
            tri = points[f]
            candidates = np.all(tri.max(1) > low+1e-7, axis=1) & np.all(tri.min(1) < high-1e-7, axis=1)
            hits = int(triangle_box_intersections(tri[candidates], low, high).sum())
            if hits:
                violations.append({"frame": frame, "body": pair["body"], "support": pair["support"], "triangles": hits})
    support_checks = []
    s.frame_set(1)
    for support in c.get("supports", []):
        moving = bpy.data.objects[bodies[support["body"]]["object"]]
        fixed = bpy.data.objects[bodies[support["support"]]["object"]]
        v, _ = mesh_data(moving); sv, _ = mesh_data(fixed)
        M, SM = np.array(moving.matrix_world), np.array(fixed.matrix_world)
        w, sw = v @ M[:3, :3].T+M[:3, 3], sv @ SM[:3, :3].T+SM[:3, 3]
        gap = float(w[:, 2].min()-sw[:, 2].max())
        overlap = np.all(np.minimum(w.max(0)[:2], sw.max(0)[:2]) >= np.maximum(w.min(0)[:2], sw.min(0)[:2]))
        support_checks.append({**support, "gap_m": gap, "passed": bool(overlap and abs(gap) <= support.get("tolerance_m", .005))})
    result = {"status": "passed" if not violations and all(r["passed"] for r in support_checks) else "needs_review",
              "violations": violations, "supports": support_checks, "sample_rate_hz": s.render.fps*rate,
              "scope": "Evaluated visual meshes vs conservative oriented support boxes, sampled; initial Z-up support links only. Not continuous collision/stability certification."}
    write_json(Path(directory) / "geometry_validation.json", result)
    return result


def main():
    import bpy
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    job = read_json(args.job)
    bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False, use_scripts=False)
    bpy.context.preferences.filepaths.save_version = 0
    action = job["action"]
    in_memory = job["config"].get("delivery", {}).get("in_memory", False)
    if action == "extract":
        result = extract(job["config"], job["reference"], job["out"], save_blend=not in_memory)
    elif action == "bake" or (action in {"geometry_check", "render"} and in_memory):
        result = bake_from_job(job, save_blend=not in_memory)
        if action == "geometry_check":
            result = geometry_check(job["config"], job["out"])
        elif action == "render":
            from photara_forge.video_sim.render import render_cameras
            result = render_cameras(job["config"], job["reference"], job["out"])
    elif action == "geometry_check":
        result = geometry_check(job["config"], job["out"])
    elif action == "render":
        from photara_forge.video_sim.render import render_cameras
        result = render_cameras(job["config"], job["reference"], job["out"])
    else:
        raise ValueError(f"Unknown Blender job: {action}")
    write_json(Path(job["out"]) / "worker_result.json", result)
    print("PHOTARA_VIDEO_SIM_DONE", flush=True)


def bake_from_job(job, *, save_blend=False):
    import bpy
    config = job["config"]
    if config.get("delivery", {}).get("in_memory", False):
        bpy.context.scene.frame_set(int(config.get("scene_reference_frame", 1)))
        apply_visual_meshes(config)
    return bake(config, job["geometry"], job["plan"], job["physics"],
                job["out"], job.get("reference"), save_blend=save_blend)


if __name__ == "__main__":
    main()
