"""Replay the service towel manipulation from the frame-3070 USD handoff."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, Tf
from scipy.spatial import HalfspaceIntersection
from scipy.spatial.transform import Rotation
from stiff_physics import Config, Engine
from photara_forge.video_sim.physics import interpolate_rigid
from .arm_ik import ArmIK


def run(options):
    w = options.output.resolve()
    w.mkdir(parents=True, exist_ok=True)
    if not options.resume and any(w.iterdir()):
        raise ValueError("Use an empty output directory for a fresh solve")
    start = 3070
    stop = options.stop
    ns = options.substeps
    dt = 1 / (30 * ns)
    wipe_finish = 3737
    reference = Path(__file__).with_name("reference_motion.npz")
    with options.scene.open("rb") as stream:
        file_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with reference.open("rb") as stream:
        file_digest += hashlib.file_digest(stream, "sha256").hexdigest()
    ref = np.load(reference)
    names = ref["links"]
    L = ref["link_table"]
    q = ref["arm_reference"]
    recorded_jaw = ref["recorded_jaw"]
    usd = Usd.Stage.Open(str(options.scene.resolve()))
    if usd.GetEndTimeCode() != 3070 or usd.GetTimeCodesPerSecond() != 30:
        raise ValueError("Expected the 3070-frame, 30 fps service scene")
    tip = UsdGeom.XformCache(3070)
    table = usd.GetPrimAtPath("/World/TableFrame")
    T = np.array(tip.GetLocalToWorldTransform(table)).T
    Ti = np.linalg.inv(T)
    robot = usd.GetPrimAtPath("/World/Robot")
    ik = ArmIK(
        names,
        ref["joints"],
        robot.GetAttribute("sim:kinematicURDF").Get(),
        use_waist=True,
    )
    geom = UsdGeom.TetMesh.Get(usd, "/World/TableFrame/Towel/FEM")
    vol = np.asarray(
        geom.GetPrim().GetAttribute("sim:stressFreePoints").Get(), dtype="d"
    )
    tet = np.asarray(geom.GetTetVertexIndicesAttr().Get())
    rest_det = np.linalg.det(vol[tet][:, 1:] - vol[tet][:, :1])
    mesh = UsdGeom.Mesh.Get(usd, "/World/TableFrame/Towel/Surface")
    uv = np.asarray(mesh.GetPrim().GetAttribute("sim:femVertexIndices").Get())
    weight = np.asarray(mesh.GetPrim().GetAttribute("sim:femWeights").Get())
    render_face = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    axes = np.array([[0, -1, 0], [0, 1, 0]])

    def group_mesh(prim, world_to_local):
        parts = []
        for child in Usd.PrimRange(prim):
            if (
                not child.IsA(UsdGeom.Mesh)
                or child.GetDisplayName() == "Optional_Removable_Label"
            ):
                continue
            m = UsdGeom.Mesh(child)
            points = np.asarray(m.GetPointsAttr().Get())
            faces = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            transform = world_to_local @ np.array(tip.GetLocalToWorldTransform(child)).T
            parts.append(
                trimesh.Trimesh(
                    points @ transform[:3, :3].T + transform[:3, 3], faces, process=True
                )
            )
        return trimesh.util.concatenate(parts)

    def link_mesh(name):
        prim = usd.GetPrimAtPath("/World/Robot/" + str(name))
        return group_mesh(
            prim, np.linalg.inv(np.array(tip.GetLocalToWorldTransform(prim)).T)
        )

    prop_meshes = {
        str(name): group_mesh(
            usd.GetPrimAtPath("/World/Objects/" + Tf.MakeValidIdentifier(str(name))), Ti
        )
        for name in ref["props"]
    }

    def ease(u):
        u = np.clip(u, 0.0, 1.0)
        return u * u * u * (10 + u * (-15 + 6 * u))

    def raised(pose, dz=0.0, dy=0.0):
        H = pose.copy()
        H[:3, 3] += [0, dy, dz]
        return H

    def move(a, b, u):
        return interpolate_rigid(a[None], b[None], float(ease(u)))[0]

    pieces = [link_mesh(names[j]) for j in ik.fingers]
    palm_full = link_mesh(names[ik.palm])
    box = trimesh.creation.box((1.22951, 0.59881, 0.032))
    box.apply_translation([1.22951 / 2, 0.59881 / 2, -0.016])
    dirs = trimesh.creation.icosphere(subdivisions=1).vertices
    mount = trimesh.convex.convex_hull(
        HalfspaceIntersection(
            np.c_[dirs, -np.max(palm_full.vertices @ dirs.T, axis=0) - 0.00012],
            palm_full.vertices.mean(0),
        ).intersections
    )
    engine_start = start
    engine_idx = 0

    def usd_pose(index):
        link = usd.GetPrimAtPath("/World/Robot/" + str(names[index]))
        return Ti @ np.asarray(tip.GetLocalToWorldTransform(link)).T

    p0 = usd_pose(ik.palm)
    held_palm = p0[None]
    held_jaws = np.asarray([[usd_pose(j) for j in ik.fingers]])
    settled = np.array(geom.GetPointsAttr().Get(), dtype="d")
    held_volume = settled[None]
    held_N = np.zeros((1, 8, 2, 3))
    held_joints = np.asarray(
        usd.GetPrimAtPath("/World/Robot").GetAttribute("sim:jointPosition").Get(3070)
    )[ik.indices][None]
    held_support = [0.0]
    qopen = 0.0232
    wet_handoff = usd.GetPrimAtPath("/World/Water")
    ids = np.array(wet_handoff.GetAttribute("sim:spilledParticleIds").Get())
    wet_world = np.array(wet_handoff.GetAttribute("points").Get(3070))[ids]
    seed_wet = np.full(len(ids), -1, dtype=int)
    assert len(ids) == 24
    J = np.repeat(np.eye(4)[None], 2, axis=0)
    J[:, 1, 3] = axes[:, 1] * float(
        (np.linalg.inv(p0) @ held_jaws[engine_idx])[1, 1, 3]
    )
    reference_jaw = J[:, 1, 3] * axes[:, 1]
    reference_jaw.copy()
    settings = np.array([np.eye(4), p0, *(p0 @ J)])
    os.chdir(w)  # Native timing output belongs with the run.
    e = Engine(
        Config(
            dt=dt,
            gravity=(0, 0, -9.81),
            ground_normal=(0, 0, 1),
            ground_offset=-0.65,
            absolute_dhat=0.00125,
            friction_rate=0.78,
            gd_friction_rate=0.65,
            preconditioner_type=1,
            newton_iter_cap=42,
            collision_detection_buff_scale=0.8,
            velocity_damping=0.027,
            prismatic_strength_ratio=1e7,
            prismatic_driving_strength_ratio=1.0e4,
            newton_velocity_tol=0.0028,
            pcg_tol=1e-6,
            energy_abs_tol=1.0e-10,
            energy_rel_tol=1.0e-9,
        )
    )
    e.set_log_level(0)
    parts = []
    for mesh in pieces:
        components = sorted(mesh.split(only_watertight=False), key=lambda v: -v.area)
        parts.append(
            trimesh.util.concatenate(
                [
                    m if j in (0, 3) or len(m.faces) < 8 else m.convex_hull
                    for j, m in enumerate(components)
                ]
            )
        )
    mesh_list = [box, mount, *parts]
    for j, (mesh, X) in enumerate(zip(mesh_list, settings)):
        e.load_mesh_from_data(
            mesh.vertices,
            mesh.faces,
            body_type="ABD",
            boundary_type=("Fixed" if j == 0 else "Free"),
            transform=X,
            young_modulus=1e9,
        )
        if j > 0:
            e.native.set_abd_body_mass(j, 0.19138 if j == 1 else 0.0867)
        if j >= 2:
            e.native.set_body_friction(j, 1.35)
    dirs = trimesh.creation.icosphere(subdivisions=1).vertices
    for j, (owner, m) in enumerate(prop_meshes.items(), 4):
        v = m.vertices
        if owner == "Plate":
            hull = trimesh.Trimesh(
                ref["plate_vertices"], ref["plate_faces"], process=False
            )
        elif owner == "Cup":
            hull = m.simplify_quadric_decimation(face_count=1100)
            hull.remove_unreferenced_vertices()
            hull.vertices += 0.00017 * hull.vertex_normals
        else:
            hull = trimesh.convex.convex_hull(
                HalfspaceIntersection(
                    np.c_[dirs, -np.max(v @ dirs.T, axis=0) - 0.00012], v.mean(0)
                ).intersections
            )
        e.load_mesh_from_data(
            hull.vertices,
            hull.faces,
            body_type="ABD",
            boundary_type="Fixed",
            young_modulus=1e9,
        )
        for fixed in [0, 1, *range(4, j)]:
            e.native.add_collision_exclusion(fixed, j)
    driver_ids = np.arange(11, 14, dtype=np.int32)
    cloth_id = 14
    for idx, driver in enumerate(driver_ids):
        physical = idx + 1
        pose = settings[physical]
        e.load_mesh_from_data(
            box.vertices,
            box.faces,
            body_type="ABD",
            boundary_type="Fixed",
            transform=pose,
            young_modulus=1e9,
        )
        for other in range(int(driver)):
            e.native.add_collision_exclusion(int(driver), other)
        e.add_fixed_joint(int(driver), physical, pose[:3, 3], pose[:3, 0], pose[:3, 2])
    for driver in driver_ids:
        e.native.add_collision_exclusion(int(driver), cloth_id)
        e.add_ground_collision_skip(int(driver))
    # Refine the exported, folded envelope into two touching plies joined at the rear fold.
    outer_count = len(vol)
    half = outer_count // 2
    outer_tet = tet.copy()
    lo = np.arange(half)
    hi = lo + half
    seam = vol[:half, 1] >= vol[:half, 1].max() - 0.0003
    internal_lo = lo + outer_count
    internal_hi = internal_lo.copy()
    internal_hi[~seam] = np.arange((~seam).sum()) + outer_count + half

    def folded_layers(nodes):
        low, high = nodes[:half], nodes[half:]
        mid = 0.5 * (low + high)
        gap = np.minimum(0.0011, 0.12 * (high[:, 2] - low[:, 2]))
        gap[seam] = 0.0
        lower = mid.copy()
        upper = mid.copy()
        lower[:, 2] -= gap
        upper[:, 2] += gap
        # The returned inner surfaces set back the lower hem, preserving the outer limits measured at handoff.
        front = np.clip(1.0 - (vol[:half, 1] - vol[:half, 1].min()) / 0.022, 0.0, 1.0)
        lower[:, 1] += 0.004 * front
        upper[:, 1] += 0.0007 * front
        return np.vstack([nodes, lower, upper[~seam]])

    lower_tet = np.r_[lo, internal_lo][tet]
    upper_tet = np.r_[internal_hi, hi][tet]
    layer_tet = np.vstack([lower_tet, upper_tet])
    layer_rest = folded_layers(vol)
    layer_start = folded_layers(settled)
    newdet = np.linalg.det(layer_rest[layer_tet][:, 1:] - layer_rest[layer_tet][:, :1])
    assert min(newdet) > 0
    rho = 145.0 * rest_det.sum() / newdet.sum()
    tet = layer_tet
    rest_det = newdet
    e.load_mesh_from_data(
        layer_rest,
        tet,
        verts_per_face=4,
        dimensions=3,
        body_type="FEM",
        young_modulus=4e4,
    )
    e.native.set_soft_body_density(cloth_id, rho)
    print(
        "Internal layer refinement; outer handoff nodes preserved",
        outer_count,
        len(layer_rest),
        "mass kg",
        rho * newdet.sum() / 6,
        flush=True,
    )
    e.native.set_body_friction(cloth_id, 1.0)
    for a, b in [(0, 1), (1, 2), (1, 3), (2, 3)]:
        e.native.add_collision_exclusion(a, b)
    e.finalize()
    driver_cal = np.linalg.inv(settings[1:]) @ e.get_abd_body_transforms(driver_ids)
    for i in range(3):
        e.native.set_fixed_joint_strength(i, 180.0)
    keys = np.arange(4, dtype=np.int32)
    bodies = e.get_bodies()
    cloth = bodies[cloth_id]
    fingers = bodies[2:4]
    cal = np.linalg.inv(settings) @ e.get_abd_body_transforms(keys)
    uncal = np.linalg.inv(cal)

    e.teleport_fem_vertices(
        np.ascontiguousarray(layer_start), np.zeros_like(layer_start)
    )
    held_volume = layer_start[None]
    e.native.reset_transient_contact_state()
    command = np.full(2, qopen)
    last_command = command.copy()
    np.zeros(2)
    checkpoint = (w / "trial.ckpt").as_posix()

    def contact(body):
        return (
            e.get_pair_contact_force(
                cloth.vertex_offset,
                cloth.vertex_count,
                body.vertex_offset,
                body.vertex_count,
            )
            / dt**2
        )

    def vertices():
        return e.get_vertices()[
            cloth.vertex_offset : cloth.vertex_offset + cloth.vertex_count
        ].copy()

    def joints(frame, H, prev):
        frame -= 1
        arm, angle, prev, x, y = ik.solve(
            L[frame - 3069], q[frame - 3069, ik.indices], H, prev
        )
        if x > 0.0015 or y > 0.032:
            # Retain the nearest reachable wrist position as the measured torso moves.
            for backoff in (0.002, 0.004, 0.008, 0.014):
                alternative = H.copy()
                alternative[1, 3] -= backoff
                retry, angles, adjusted, translation, orientation = ik.solve(
                    L[frame - 3069], q[frame - 3069, ik.indices], alternative, prev
                )
                if translation <= 0.0015 and orientation <= 0.032:
                    return retry[ik.palm], angles, adjusted
            raise RuntimeError(
                f"Arm cannot reach {frame + 1}: {x:.4g} m, {y:.4g} rad; {H[:3, 3]}"
            )
        return arm[ik.palm], angle, prev

    palm = list(held_palm)
    Jout = list(held_jaws)
    VV = list(held_volume)
    FF = list(held_N)
    theta = list(held_joints)
    support = list(held_support)
    last_command = (
        np.full(
            2,
            float(
                (
                    (np.linalg.inv(held_palm[-1]) @ held_jaws[-1])[:, 1, 3] * axes[:, 1]
                ).mean()
            ),
        )
        - reference_jaw
    )
    last_reaction = np.linalg.norm(held_N[-1], axis=-1).mean(0)
    previous = theta[-1] - q[start - 3070, ik.indices]
    wet = None
    touch = None
    wet_radius = float(wet_handoff.GetAttribute("sim:radiusM").Get())
    held_clearance = 0

    def save():
        frames = np.arange(3071, 3070 + len(VV))
        slot = (slot_state[0] + 1) % 2
        native = w / f"committed-{slot}.ckpt"
        native.unlink(missing_ok=True)
        e.native.save_checkpoint(native.as_posix())
        if not native.is_file():
            raise IOError(f"Missing checkpoint {native}")
        snapshot = w / "motion.pending.npz"
        np.savez_compressed(
            snapshot,
            slot=slot,
            trim=trim,
            ztrim=ztrim,
            yaw_shift=yaw_shift,
            shift=shift,
            avoiding=avoiding,
            selected_target=selected_target,
            lost_count=held_clearance,
            file_digest=file_digest,
            substeps=ns,
            frames=frames,
            volume=np.asarray(VV)[1:, :outer_count],
            native_layer_volume=np.asarray(VV)[1:],
            native_layer_tetra=tet,
            native_layer_rest=layer_rest,
            contact_N=FF[1:],
            jaws=Jout[1:],
            palm=palm[1:],
            arm_joints=theta[1:],
            joint_columns=ik.indices,
            table_support_N=support[1:],
            tetra=outer_tet,
            wet_contact_frame=touch,
            contact_samples_per_frame=np.full(len(frames), ns),
            physics_substeps_per_frame=np.full(len(frames), ns),
            release_begin_frame=3837,
            wipe_motion_end_frame=wipe_finish,
        )
        os.replace(snapshot, w / "motion.npz")
        slot_state[0] = slot

    # The prescribed-body API teleports its targets. Check the traversed interval against the actual FEM boundary before committing each substep.
    tet_faces = tet[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    surface, count = np.unique(np.sort(tet_faces, axis=1), axis=0, return_counts=True)
    surface = surface[count == 1]
    guards = []
    for idx, real in enumerate([palm_full, *pieces]):
        guy = trimesh.collision.CollisionManager()
        guy.add_object(str(idx), real)
        guards.append(guy)

    def shell_tree(v):
        guy = trimesh.collision.CollisionManager()
        guy.add_object("cloth", trimesh.Trimesh(v, surface, process=False))
        return guy

    def poses_at(h, close):
        local = J.copy()
        local[:, :3, 3] += axes * close[:, None]
        return np.concatenate((h[None], h @ local), axis=0)

    def clearance(poses, shape):
        for idx, (guy, tr) in enumerate(zip(guards, poses)):
            guy.set_transform(str(idx), tr)
        return min(guy.min_distance_other(shape) for guy in guards)

    prop = trimesh.collision.CollisionManager()
    near_props = {}
    obstacle_centers = {}
    obstacle_bounds = {}
    for owner, m in prop_meshes.items():
        prop.add_object(owner, m)
        if str(owner) in ("Plate", "Cup"):
            guard = trimesh.collision.CollisionManager()
            guard.add_object(str(owner), m)
            near_props[str(owner)] = guard
            obstacle_centers[str(owner)] = m.bounds.mean(0)[:2]
            obstacle_bounds[str(owner)] = m.bounds.copy()
    deskguard = trimesh.collision.CollisionManager()
    deskguard.add_object("table", box)
    shift = np.zeros(2)
    yaw_shift = 0.0
    selected_target = -1

    def keep_pads_off_desk(H, relative, qmargin=0.00235):
        low = 1.0
        for mesh, pose in zip((palm_full, *pieces), (H, *(H @ relative))):
            xyz = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
            on = (
                (xyz[:, 0] >= -0.001)
                & (xyz[:, 0] < 1.231)
                & (xyz[:, 1] >= -0.001)
                & (xyz[:, 1] < 0.600)
            )
            if on.any():
                low = min(low, xyz[on, 2].min())
        target = H.copy()
        target[2, 3] += max(0.0, qmargin - low)
        return target

    def restore_native(path):
        e.native.load_checkpoint(path)
        # Restore inertial predictions, which are omitted from the native state file.
        free = keys[1:]
        prediction = e.get_abd_body_transforms(free) + dt * e.get_abd_body_velocities(
            free
        )
        prediction[:, 2, 3] -= 9.81 * dt**2
        e.teleport_abd_bodies(free, prediction)
        e.native.load_checkpoint(path)
        e.get_vertex_contact_forces(include_ground=True, components="normal")

    resume = 3070
    slot_state = [1]
    loaded = {}
    if options.resume:
        with np.load(w / "motion.npz") as old:
            resume = int(old["frames"][-1])
            slot_state[0] = int(old["slot"])
            if old["file_digest"].item() != file_digest or int(old["substeps"]) != ns:
                raise ValueError("Checkpoint inputs or time step differ")
            loaded = {
                key: old[key]
                for key in (
                    "trim",
                    "ztrim",
                    "shift",
                    "yaw_shift",
                    "avoiding",
                    "selected_target",
                    "lost_count",
                )
            }
        if stop <= resume:
            raise ValueError("Stop frame must follow checkpoint")
    if resume > 3070:
        with np.load(w / "motion.npz") as a:
            k = resume - 3070
            assert int(a["frames"][k - 1]) == resume
            for seq, field in [
                (palm, "palm"),
                (Jout, "jaws"),
                (VV, "native_layer_volume"),
                (theta, "arm_joints"),
                (FF, "contact_N"),
                (support, "table_support_N"),
            ]:
                seq.extend(a[field][:k])
            seed_wet = a["wet_contact_frame"]
            seed_wet[seed_wet > resume] = -1
        restore_native((w / f"committed-{slot_state[0]}.ckpt").as_posix())
        print(
            "Restored jaw reaction",
            np.round([np.linalg.norm(contact(b)) for b in fingers], 3),
            flush=True,
        )

        assert np.max(abs(vertices() - VV[-1])) < 1e-7
        last_reaction = np.linalg.norm(FF[-1], axis=-1).mean(0)
        last_command = (
            np.full(
                2, ((np.linalg.inv(palm[-1]) @ Jout[-1])[:, 1, 3] * axes[:, 1]).mean()
            )
            - reference_jaw
        )
        previous = theta[-1] - q[resume - 3070, ik.indices]
    for f in range(resume + 1, stop + 1):
        if f == resume + 1:
            wet = (wet_world - T[:3, 3]) @ T[:3, :3]
            touch = seed_wet.copy()
            nom = ref["palm_nominal"]
            toward = ref["palm_wipe"]
            trim = 0.0
            ztrim = 0.0
            shift = np.zeros(2)
            yaw_shift = 0.0
            avoiding = np.zeros(3)
            xaxis = np.array([0.0, np.cos(np.deg2rad(28.0)), -np.sin(np.deg2rad(28.0))])
            yaxis = Rotation.from_rotvec(np.deg2rad(68.0) * xaxis).apply(
                [-1.0, 0.0, 0.0]
            )
            scoop_rot = np.column_stack((xaxis, yaxis, np.cross(xaxis, yaxis)))
            lower = pieces[0].vertices @ scoop_rot.T
            nose = lower[lower[:, 1] > lower[:, 1].max() - 0.001].mean(0)
            support_pose = np.eye(4)
            support_pose[:3, :3] = scoop_rot
            support_pose[:3, 3] = np.array(
                [1.144 - nose[0], 0.033 - nose[1], 0.0022 - lower[:, 2].min()]
            )
            # Position the lower fingertip along the accessible near hem, independently of symmetric jaw travel.
            pickup_pose = support_pose.copy()
            pickup_pose[:3, 3] += scoop_rot[:, 1] * 0.0232
            above = pickup_pose.copy()
            above[2, 3] += 0.066
            if loaded:
                trim = float(loaded["trim"])
                ztrim = float(loaded["ztrim"])
                shift = loaded["shift"]
                yaw_shift = float(loaded["yaw_shift"])
                avoiding = loaded["avoiding"]
                selected_target = int(loaded["selected_target"])
                held_clearance = int(loaded["lost_count"])

        def interpolate_sample(arr, sample):
            k = np.clip(sample - 3071, 0, len(arr) - 1)
            i = min(int(k), len(arr) - 2)
            return interpolate_rigid(arr[i][None], arr[i + 1][None], float(k - i))[0]

        if f <= 3087:
            H = move(p0, above, (f - 3070) / 17)
        elif f <= 3105:
            H = move(above, pickup_pose, (f - 3087) / 15)
        elif f <= 3140:
            H = pickup_pose.copy()
        elif f < 3615:
            H = interpolate_sample(nom, f)
        elif f <= 3737:
            ix = np.interp(
                f,
                [3615, 3632, 3650, 3675, 3712, 3737],
                [3615, 3655, 3700, 3740, 3770, 3802],
            )
            H = interpolate_sample(toward, ix)
            u = ease((f - 3630) / 22) * (1 - ease((f - 3720) / 17))
            H[:3, 3] += np.array([0.0018 * u, 0.0058 * u, 0])
        elif f <= 3836:
            if f == 3738 or f == resume + 1:
                A = palm[3737 - 3070].copy()
                B = raised(A, 0.076, -0.045)
                C = interpolate_sample(nom, 3810)
                D = interpolate_sample(nom, 3908)
            nodes = [(3737, A), (3754, B), (3802, C), (3825, D), (3836, D)]
            k = min(
                np.searchsorted([v[0] for v in nodes], f, side="right") - 1,
                len(nodes) - 2,
            )
            l, r = nodes[k : k + 2]
            H = move(l[1], r[1], (f - l[0]) / (r[0] - l[0]))
        else:
            H = interpolate_sample(
                nom, np.interp(f, [3836, 3867, 3944], [3908, 3931, 3944])
            )
        rec = float(np.clip(recorded_jaw[f - 3070], -0.02, 0.0245))
        if f < 3116:
            rec = 0.0232
        elif f <= 3836:
            rec = 0.0232 + (0.002 - 0.0232) * ease((f - 3105) / 20)
        if 3102 < f <= 3320:
            qjaw = ((np.linalg.inv(palm[-1]) @ Jout[-1])[:, 1, 3] * axes[:, 1]).mean()
            grip = support_pose.copy()
            grip[:3, 3] += scoop_rot[:, 1] * qjaw
            grip[1, 3] += 0.054 * ease((f - 3102) / 30)
            grip[2, 3] += 0.251 * ease((f - 3143) / 68)
            # Shift around the supported pad while carrying to the wet area, then descend.
            last = nom[3320 - 3071]
            local = np.array([0.13, 0.0, 0.0])
            first = grip[:3, 3] + grip[:3, :3] @ local
            finish = last[:3, 3] + last[:3, :3] @ local
            centre = first.copy()
            centre[:2] += (finish[:2] - first[:2]) * ease((f - 3170) / 127)
            centre[2] += (finish[2] - first[2]) * ease((f - 3247) / 73)
            rot = move(grip, last, (f - 3230) / 90)[:3, :3]
            H[:3, :3] = rot
            H[:3, 3] = centre - rot @ local
        H[2, 3] += 0.153 * ease((f - 3220) / 27) * (1.0 - ease((f - 3266) / 45))
        held = 3110 <= f <= 3836
        if held and max(last_reaction) > 0.05:
            trim = np.clip(
                0.985 * trim
                + np.clip(
                    (last_reaction[1] - last_reaction[0]) * 0.000035, -0.00065, 0.00065
                ),
                -0.008,
                0.008,
            )
        elif not held:
            trim *= 0.9
        H[:3, 3] += H[:3, 1] * trim
        if 3260 <= f <= 3737:
            excursion = float(support[-1]) - 0.62
            correction = np.clip(
                0.00030 * excursion + 0.00007 * max(0.0, last_reaction.max() - 10.0),
                -0.00021,
                0.00145,
            )
            ztrim = np.clip(0.996 * ztrim + correction, -0.011, 0.021)
            H[2, 3] += ztrim
        if 3310 <= f <= 3737:
            pending = np.flatnonzero(touch < 0)
            if f % 3 == 0 and len(pending):
                v = VV[-1]
                vlow = v[:, 2].min()
                if vlow < 0.009:
                    sk = np.einsum("pi,pij->pj", weight, v[uv])
                    near, dist, _ = trimesh.proximity.closest_point(
                        trimesh.Trimesh(sk, render_face, process=False), wet[pending]
                    )
                    priority = (
                        np.array([0.72, 0.087])
                        if f < 3430
                        else (
                            np.array([0.735, 0.112])
                            if f < 3510
                            else (
                                np.array([0.694, 0.118])
                                if f < 3650
                                else wet[pending].mean(0)[:2]
                            )
                        )
                    )
                    rank = dist + 0.35 * np.linalg.norm(
                        wet[pending, :2] - priority, axis=1
                    )
                    if selected_target in pending:
                        rank[pending == selected_target] -= 0.004
                    choice = int(rank.argmin())
                    selected_target = int(pending[choice])
                    delta = wet[selected_target, :2] - near[choice, :2]
                    if dist[choice] < 0.065 and np.isfinite(delta).all():
                        arm = palm[-1]
                        pivot = arm[:3, 3] + arm[:3, :3] @ np.array([0.105, 0.0, 0.0])
                        r = near[choice, :2] - pivot[:2]
                        tangent = np.array([-r[1], r[0]])
                        omega = np.clip(
                            0.40
                            * delta.dot(tangent)
                            / (tangent.dot(tangent) + 0.04**2),
                            -0.013,
                            0.013,
                        )
                        yaw_shift = np.clip(0.985 * yaw_shift + omega, -0.24, 0.24)
                        shift = np.clip(
                            0.985 * shift
                            + np.clip(
                                0.24 * (delta - omega * tangent), -0.00155, 0.00155
                            ),
                            [-0.021, -0.014],
                            [0.022, 0.032],
                        )
            weight_now = ease((f - 3310) / 16.0) * (1 - ease((f - 3719) / 18.0))
            rot = Rotation.from_rotvec([0.0, 0.0, yaw_shift * weight_now]).as_matrix()
            offset = H[:3, :3] @ np.array([0.105, 0.0, 0.0])
            H[:3, 3] += (np.eye(3) - rot) @ offset
            H[:2, 3] += shift * weight_now
            H[:3, :3] = rot @ H[:3, :3]
        if 3260 <= f <= wipe_finish:
            fabric_guard = shell_tree(VV[-1])
            avoid = np.zeros(3)
            for obstacle, guard in near_props.items():
                lo, hi = obstacle_bounds[obstacle]
                if np.any(VV[-1].min(0) > hi + 0.0027) or np.any(
                    VV[-1].max(0) < lo - 0.0027
                ):
                    continue
                dist, pair, info = guard.min_distance_other(
                    fabric_guard, return_names=True, return_data=True
                )
                if 0 < dist < 0.0027:
                    radial = info.point("cloth")[:2] - obstacle_centers[obstacle]
                    radial /= max(np.linalg.norm(radial), 1e-8)
                    avoid[:2] += radial * min(0.004, 1.4 * (0.0027 - dist))
            avoiding = 0.80 * avoiding + 0.20 * np.clip(avoid, -0.019, 0.019)
            H[:3, 3] += avoiding
        if f <= engine_start + 8:
            H = interpolate_rigid(
                palm[-1][None], H[None], min(1.0, 0.25 + (f - start) * 0.1)
            )[0]
        if 3380 <= f <= wipe_finish:
            dxy = H[:2, 3] - palm[-1][:2, 3]
            limit = (
                0.00085 if support[-1] > 1.5 or last_reaction.max() > 11.0 else 0.0018
            )
            H[:2, 3] = palm[-1][:2, 3] + dxy * min(
                1.0, limit / max(np.linalg.norm(dxy), 1e-12)
            )
        if f <= wipe_finish:
            relative = np.linalg.inv(palm[-1]) @ Jout[-1]
            H = keep_pads_off_desk(H, relative, 0.00075 if f < 3185 else 0.00235)
        P, Q, previous = joints(f, H, previous)
        qprev = float(reference_jaw[0] + last_command[0])
        if f < 3093 or f >= 3837:
            goal = rec
        else:
            delta = np.clip(rec - qprev, -0.00295, 0.00295)
            if max(last_reaction) > 1.2 or qprev < -0.010:
                delta = np.clip((max(last_reaction) - 6.0) * 0.00006, -0.00025, 0.00065)
            goal = float(np.clip(qprev + delta, rec, 0.0245))
        command = np.full(2, goal - reference_jaw[0])
        e.native.save_checkpoint(checkpoint)
        forces = None
        planned_pose = P.copy()
        starting_command = command.copy()
        reject = ""
        samples = np.array(
            [
                [0, 0, 0, 0, 0],
                [1.0, -0.35, 0.2, -0.38, 0.00],
                [-0.8, -0.8, 0.8, 0.38, 0.10],
                [0.1, -1.4, 1.0, 0.55, 0],
                [0.1, 0.55, 0.5, -0.55, 0.12],
                [1.9, -1.2, 0.6, -0.9, 0.25],
                [-1.8, -0.7, 0.25, 0.90, 0.25],
                [2.2, 0.9, 1.2, -0.55, 0.55],
                [-0.55, -2.0, -0.20, 1.2, -0.12],
                [0.2, -1.6, 1.9, 0.0, 0.65],
                [-1.1, 0.55, 1.5, -1.1, 0.20],
                [0.1, 0.1, 0.0, 0.0, 0.0],
                [2.0, -1.2, 1.8, 1.1, 0.6],
                [-1.7, -0.8, 1.9, 1.3, 0.8],
            ]
        )
        for retry, offset in enumerate(samples):
            if retry:
                restore_native(checkpoint)
                P = interpolate_rigid(
                    palm[-1][None], planned_pose[None], 0.4 if retry < 8 else 0.15
                )[0]
                twist = Rotation.from_rotvec(
                    [0.0008 * offset[3], -0.0012 * offset[3], np.deg2rad(offset[3])]
                ).as_matrix()
                pivot = P[:3, :3] @ np.array([0.105, 0, 0])
                P[:3, 3] += (np.eye(3) - twist) @ pivot + 0.001 * offset[:3]
                P[:3, :3] = twist @ P[:3, :3]
                if f <= wipe_finish:
                    P = keep_pads_off_desk(P, relative, 0.0019)
                P, Q, previous = joints(f, P, theta[-1] - q[f - 3071, ik.indices])
                opening = (
                    0.0004
                    if reject == "overload" or reject.startswith("finger")
                    else 0.0
                ) + 0.001 * offset[4]
                command = np.clip(
                    starting_command + opening,
                    -0.02 - reference_jaw,
                    0.0245 - reference_jaw,
                )
            reject = ""
            servo_q = float(reference_jaw[0] + last_command[0])
            servo_F = last_reaction.copy()
            measured = []
            actual_h = palm[-1].copy()
            actual_q = last_command.copy()
            body_hit = False
            for substep in range(1, ns + 1):
                u = substep / ns
                h = interpolate_rigid(palm[-1][None], P[None], u)[0]
                if 3116 <= f <= 3836:
                    # Regulate the shared opening using both measured pad reactions as the free weight transfers onto the pinch.
                    normal = 0.6 * servo_F.mean() + 0.4 * servo_F.min()
                    goal_force = 5.8 + 1.0 * ease((f - 3130) / 20)
                    travel = np.clip((normal - goal_force) * 0.007, -0.052, 0.045) * dt
                    servo_q = float(np.clip(servo_q + travel, -0.0198, 0.0245))
                    close = np.full(2, servo_q) - reference_jaw
                elif f <= 3836:
                    # The recorded shared motor displacement and the measured axial force define a compliant position servo.
                    spring = 1450.0
                    target = (
                        rec + (0.65 * servo_F.mean() + 0.35 * servo_F.max()) / spring
                    )
                    if retry:
                        target += np.clip(opening, -0.0004, 0.00085)
                    maxvel = 0.072 if servo_F.max() > 15.0 else 0.026
                    servo_q += np.clip(
                        (target - servo_q) * 0.36, -0.021 * dt, maxvel * dt
                    )
                    servo_q = float(np.clip(servo_q, rec, 0.0245))
                    close = np.full(2, servo_q) - reference_jaw
                else:
                    close = last_command + (command - last_command) * u
                # Only non-colliding drivers are prescribed. StiffGIPC solves all loaded jaw, wrist, and cloth motion together.
                tr = poses_at(h, close)
                e.move_kinematic_bodies(driver_ids, tr @ driver_cal)
                e.step()
                actual = e.get_abd_body_transforms(keys[1:]) @ uncal[1:]
                measured.append(np.array([-contact(b) for b in fingers]))
                servo_F = 0.42 * servo_F + 0.58 * np.abs(measured[-1] @ h[:3, 1])
                if clearance(actual, shell_tree(vertices())) < 1e-7:
                    body_hit = True
                    reject = "finger crosses native cloth"
                    break
                actual_h = actual[0]
                rel = np.linalg.inv(actual_h) @ actual[1:]
                motor_displacements = rel[:, 1, 3] * axes[:, 1]
                if abs(np.diff(motor_displacements).item()) > 0.00030:
                    body_hit = True
                    break
                actual_q = np.full(2, motor_displacements.mean()) - reference_jaw
            v = vertices()
            load = np.linalg.norm(measured, axis=-1).mean(0)
            ss = (
                float(np.linalg.norm(contact(bodies[0])))
                if v[:, 2].min() < 0.002
                else 0.0
            )
            if f <= start + 4 or load.max() > 48:
                print(
                    "Kinematic pressure",
                    f,
                    retry,
                    load.round(2),
                    "support",
                    round(ss, 3),
                    flush=True,
                )
            if not body_hit:
                actual = e.get_abd_body_transforms(keys[1:]) @ uncal[1:]
                for g, M, idx in zip(guards, actual, range(3)):
                    g.set_transform(str(idx), M)
                    if prop.in_collision_other(g) or deskguard.in_collision_other(g):
                        body_hit = True
                        reject = f"hand {idx} and scene"
                        break
                if not body_hit and f >= 3280:
                    skin = np.einsum("pi,pij->pj", weight, v[uv])
                    worldcloth = trimesh.collision.CollisionManager()
                    worldcloth.add_object(
                        "towel", trimesh.Trimesh(skin, render_face, process=False)
                    )
                    collided, names = prop.in_collision_other(
                        worldcloth, return_names=True
                    )
                    if collided:
                        body_hit = True
                        reject = f"fabric scene {names}"
                    if skin[:, 2].min() < -0.000025 and deskguard.in_collision_other(
                        worldcloth
                    ):
                        body_hit = True
                        reject = "fabric/table"
            if not body_hit and np.isfinite(load).all() and load.max() <= 35.0:
                P = actual_h
                command = actual_q
                _, Q, previous = joints(f, P, theta[-1] - q[f - 3071, ik.indices])
                forces = measured
                break
            if not reject:
                reject = "overload" if load.max() > 35 else "coupling"
            print(
                "CONTACT retry",
                f,
                retry,
                reject,
                load.round(2),
                round(ss, 3),
                flush=True,
            )
        if forces is None:
            raise RuntimeError(
                f"Cloth grip did not stabilize at {f}: {load}, FEM collision {body_hit}"
            )
        load.copy()
        last_command = command.copy()
        last_reaction = load.copy()
        jj = e.get_abd_body_transforms(keys[2:]) @ uncal[2:]
        observed_jaw = (np.linalg.inv(P) @ jj)[:, 1, 3] * axes[:, 1]
        if abs(np.diff(observed_jaw).item()) > 0.0003:
            raise RuntimeError(f"Mimic FK mismatch {f} {observed_jaw}")
        det = np.linalg.det(v[tet][:, 1:] - v[tet][:, :1]) / rest_det
        if det.min() <= 0:
            raise RuntimeError(
                f"Inverted towel element at frame {f}, J={det.min():.4g}"
            )
        load = np.linalg.norm(forces, axis=-1).mean(0)

        if f >= 3156 and f <= 3836:
            held_clearance = held_clearance + 1 if load.min() < 0.045 else 0
            if held_clearance > 7:
                raise RuntimeError(f"Lost bilateral supported grasp at {f} {load}")
        if wet is not None and f <= wipe_finish and ss > 0.035 and load.min() > 0.05:
            pending = np.flatnonzero(touch < 0)
            near = np.all(wet[pending] >= v.min(0) - wet_radius, axis=1) & np.all(
                wet[pending] <= v.max(0) + wet_radius, axis=1
            )
            if near.any():
                sv = np.einsum("pi,pij->pj", weight, v[uv])
                _, dist, _ = trimesh.proximity.closest_point(
                    trimesh.Trimesh(sv, render_face, process=False), wet[pending[near]]
                )
                touch[pending[near][dist <= wet_radius]] = f
        VV.append(v)
        FF.append(np.asarray(forces))
        Jout.append(jj)
        palm.append(P)
        theta.append(Q)
        support.append(ss)
        if f % 5 == 0 or f < start + 4 or f == stop:
            print(
                "OUTER CLOTH",
                f,
                "jaw",
                load.round(2),
                "table",
                round(ss, 3),
                "low z",
                round(float(v[:, 2].min()), 4),
                "palm",
                P[:3, 3].round(4),
                "foot xy",
                v[np.argsort(v[:, 2])[:30], :2].mean(0).round(4),
                "wet touched",
                None if touch is None else int((touch >= 0).sum()),
                "newly wet",
                np.flatnonzero(touch > start),
                flush=True,
            )
        if f <= start + 2 or f % 5 == 0 or f == stop:
            save()
    print(
        "Reached frame",
        stop,
        "table particles touched",
        int(np.count_nonzero(touch >= 0)),
        "of",
        len(touch),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop", type=int, default=3944)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    if not 3071 <= options.stop <= 3944 or options.substeps < 1:
        parser.error("Invalid stop frame or substep count")
    run(options)
