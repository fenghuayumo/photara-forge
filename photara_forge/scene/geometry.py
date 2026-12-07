"""Parametric mesh builders.

The builders produce watertight meshes in part-local coordinates.  Structured
transforms are applied afterwards, so the Scene Graph remains the source of
truth and every output can be regenerated from parameters.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import trimesh

from photara_forge.scene.graph import PartNode, SceneGraph


def _positive(value: float, name: str) -> float:
    value = float(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def build_rounded_panel(parameters: dict) -> trimesh.Trimesh:
    """Closed rounded rectangular panel with a continuous bent mid-surface.

    Width/depth lie in local XY; thickness is local Z separation, not a
    zero-thickness surface. Bend curves across X; crown raises the centre.
    """
    w, d, t = [_positive(parameters[k], k) for k in ('width', 'depth', 'thickness')]
    r = _positive(parameters['corner_radius'], 'corner_radius')
    bend, crown = float(parameters.get('bend', 0)), float(parameters.get('crown', 0))
    if not np.isfinite([w, d, t, r, bend, crown]).all() or r >= min(w, d)/2:
        raise ValueError('rounded panel requires finite values and radius below half the shorter side')
    if abs(bend) > w/2 or abs(crown) > min(w, d)/4:
        raise ValueError('rounded panel curvature exceeds bounded range')
    boundary = []
    for cx, cy, start in [(w/2-r, d/2-r, 0), (-w/2+r, d/2-r, 90),
                          (-w/2+r, -d/2+r, 180), (w/2-r, -d/2+r, 270)]:
        a = np.deg2rad(np.linspace(start, start+90, 9))
        boundary.extend(np.column_stack([cx+r*np.cos(a), cy+r*np.sin(a)]))
    boundary = np.asarray(boundary)
    # Sample straight sides as well as corner arcs. Otherwise a bent panel's
    # wide interior strips become planar facets despite smooth shading.
    closed = np.vstack([boundary, boundary[0]])
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    samples = np.linspace(0., lengths[-1], 128, endpoint=False)
    boundary = np.column_stack([np.interp(samples, lengths, closed[:, axis]) for axis in range(2)])
    n, rings = len(boundary), 10
    xy = np.vstack([np.zeros((1, 2)), *[boundary*i/rings for i in range(1, rings+1)]])
    z = bend*(2*xy[:, 0]/w)**2 + crown*(1-(2*xy[:, 0]/w)**2)*(1-(2*xy[:, 1]/d)**2)
    vertices = np.vstack([np.column_stack([xy, z-t/2]), np.column_stack([xy, z+t/2])])
    count = len(xy)
    cap = [[0, 1+j, 1+(j+1) % n] for j in range(n)]
    for ring in range(rings-1):
        for j in range(n):
            a, b = 1+ring*n+j, 1+ring*n+(j+1) % n
            cap.extend([[a, b, b+n], [a, b+n, a+n]])
    faces = [list(reversed(f)) for f in cap] + [[v+count for v in f] for f in cap]
    for j in range(n):
        a, b = 1+(rings-1)*n+j, 1+(rings-1)*n+(j+1) % n
        faces.extend([[a, b, b+count], [a, b+count, a+count]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.fix_normals()
    return mesh


def build_tapered_leg(parameters: dict) -> trimesh.Trimesh:
    """Splayed square leg with horizontal floor and attachment faces."""
    top, bottom, h = [_positive(parameters[k], k) for k in ('top_width', 'bottom_width', 'height')]
    offset = np.asarray(parameters.get('foot_offset', [0, 0]), dtype=float)
    if offset.shape != (2,) or not np.isfinite([top, bottom, h, *offset]).all() or np.linalg.norm(offset) > h:
        raise ValueError('invalid leg offset or dimensions')
    square = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    vertices = np.vstack([np.column_stack([square*bottom+offset, np.full(4, -h/2)]),
                          np.column_stack([square*top, np.full(4, h/2)])])
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i+1) % 4
        faces.extend([[i, j, j+4], [i, j+4, i+4]])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def build_fluted_bottle(parameters: dict) -> trimesh.Trimesh:
    """Hollow profiled bottle with bounded, smoothly twisting radial flutes.

    Profile is an ascending outer [radius,z] envelope. The rim joins outer and
    inner surfaces; two bottom disks retain real bottom thickness.
    """
    profile = np.asarray(parameters['profile'], dtype=float)
    if profile.ndim != 2 or profile.shape[1] != 2 or not 2 <= len(profile) <= 128:
        raise ValueError('bottle profile must have 2..128 radius/z rows')
    wall = _positive(parameters['wall_thickness'], 'wall_thickness')
    bottom = _positive(parameters.get('bottom_thickness', wall*2), 'bottom_thickness')
    depth = float(parameters.get('flute_depth', 0))
    twist = float(parameters.get('twist_degrees', 0))
    phase = float(parameters.get('phase_degrees', 0))
    count, sections = parameters.get('flute_count', 4), parameters.get('sections', 96)
    if (not np.isfinite(profile).all() or not np.isfinite([wall, bottom, depth, twist, phase]).all()
            or np.any(profile[:, 0] <= wall+depth) or np.any(np.diff(profile[:, 1]) <= 0)
            or not 0 <= depth <= profile[:, 0].max()*.25 or abs(twist) > 180
            or int(count) != count or not 2 <= count <= 12
            or int(sections) != sections or not 32 <= sections <= 128):
        raise ValueError('invalid bounded fluted bottle dimensions')
    z0, z1 = profile[0, 1], profile[-1, 1]
    height = z1-z0
    if bottom >= height/4:
        raise ValueError('bottom thickness exceeds bottle height')
    # Insert intermediate sections so twisting flutes cannot be reduced to one
    # long straight diagonal between the source profile's shoulder and base.
    z = np.unique(np.r_[profile[:, 1], np.linspace(z0, z1, 49)])
    radius = np.interp(z, profile[:, 1], profile[:, 0])
    fraction = (z-z0)/height
    progress = np.clip((fraction-.22)/.42, 0, 1)
    progress = progress*progress*(3-2*progress)
    envelope = np.minimum(np.clip(fraction/.10, 0, 1), np.clip((1-fraction)/.10, 0, 1))
    angle = np.linspace(0, 2*np.pi, int(sections), endpoint=False)
    groove_phase = np.deg2rad(phase+twist*progress)
    grooves = np.exp(-.5*(np.sin(count/2*(angle[None, :]-groove_phase[:, None]))/.26)**2)
    outer_radius = radius[:, None]-depth*envelope[:, None]*grooves
    outer = np.stack([outer_radius*np.cos(angle), outer_radius*np.sin(angle),
                      np.broadcast_to(z[:, None], outer_radius.shape)], axis=2)
    inner = outer.copy()
    inner[:, :, :2] *= ((outer_radius-wall)/outer_radius)[:, :, None]
    inner[:, :, 2] = np.maximum(inner[:, :, 2], z0+bottom)
    # Retain one inner ring per height, including exactly one bottom ring.
    keep = np.r_[True, np.diff(inner[:, 0, 2]) > 1e-12]
    rings = np.concatenate([outer, inner[keep][::-1]])
    n = int(sections)
    verts = rings.reshape(-1, 3).tolist()
    faces = []
    for ring in range(len(rings)-1):
        for j in range(n):
            a, b = ring*n+j, ring*n+(j+1) % n
            faces.extend([[a, b, b+n], [a, b+n, a+n]])
    for start, height_z, reverse in [(0, z0, True), ((len(rings)-1)*n, z0+bottom, False)]:
        centre = len(verts)
        verts.append([0., 0., height_z])
        for j in range(n):
            f = [centre, start+j, start+(j+1) % n]
            faces.append(f[::-1] if reverse else f)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.fix_normals()
    return mesh


def build_lathe_mesh(parameters: dict) -> trimesh.Trimesh:
    if "profile" in parameters:
        profile = np.asarray(parameters["profile"], dtype=np.float64)
    else:
        outer_radius = _positive(parameters.get("outer_radius", 0.045), "outer_radius")
        height = _positive(parameters.get("height", 0.10), "height")
        wall = _positive(parameters.get("wall_thickness", 0.004), "wall_thickness")
        bottom = _positive(
            parameters.get("bottom_thickness", 0.006), "bottom_thickness"
        )
        if wall >= outer_radius:
            raise ValueError("wall_thickness must be smaller than outer_radius")
        if bottom >= height:
            raise ValueError("bottom_thickness must be smaller than height")
        inner_radius = outer_radius - wall
        profile = np.array(
            [
                [0.0, 0.0],
                [outer_radius, 0.0],
                [outer_radius, height],
                [inner_radius, height],
                [inner_radius, bottom],
                [0.0, bottom],
            ],
            dtype=np.float64,
        )
    if profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 3:
        raise ValueError("profile must be an (N, 2) array with at least 3 points")
    if np.any(profile[:, 0] < 0):
        raise ValueError("profile radii must be non-negative")
    sections = int(parameters.get("sections", 48))
    if sections < 8:
        raise ValueError("lathe sections must be >= 8")
    mesh = trimesh.creation.revolve(profile, sections=sections)
    if not mesh.is_watertight:
        mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
        mesh.fix_normals()
    return mesh


def build_torus_arc_mesh(parameters: dict) -> trimesh.Trimesh:
    major_radius = _positive(parameters.get("major_radius", 0.035), "major_radius")
    minor_radius = _positive(parameters.get("minor_radius", 0.006), "minor_radius")
    if minor_radius >= major_radius:
        raise ValueError("minor_radius must be smaller than major_radius")
    arc_degrees = float(parameters.get("arc_degrees", 160.0))
    if not (0.0 < arc_degrees < 360.0):
        raise ValueError("arc_degrees must be in (0, 360)")
    arc_segments = max(4, int(parameters.get("arc_segments", 24)))
    tube_sections = max(6, int(parameters.get("tube_sections", 12)))

    half = np.deg2rad(arc_degrees) / 2.0
    theta = np.linspace(-half, half, arc_segments + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, tube_sections, endpoint=False)
    centers = np.stack(
        [
            major_radius * np.cos(theta),
            np.zeros_like(theta),
            major_radius * np.sin(theta),
        ],
        axis=1,
    )
    radial = np.stack(
        [np.cos(theta), np.zeros_like(theta), np.sin(theta)], axis=1
    )
    binormal = np.tile(np.array([[0.0, 1.0, 0.0]]), (len(theta), 1))
    cos_phi = np.cos(phi)[None, :, None]
    sin_phi = np.sin(phi)[None, :, None]
    rings = (
        centers[:, None, :]
        + minor_radius * (cos_phi * radial[:, None, :] + sin_phi * binormal[:, None, :])
    )
    return _rings_to_tube(rings, close_rings=True)


def build_tube_mesh(parameters: dict) -> trimesh.Trimesh:
    path = np.asarray(parameters.get("path", []), dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
        raise ValueError("path must be an (N, 3) array with at least 2 points")
    radius = _positive(parameters.get("radius", 0.005), "radius")
    sections = max(6, int(parameters.get("sections", 12)))
    smooth = int(parameters.get("subdivisions", 0))
    if smooth > 0:
        path = _catmull_rom(path, smooth)
    tangents = np.gradient(path, axis=0)
    lengths = np.linalg.norm(tangents, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("path contains duplicate consecutive points")
    tangents /= lengths[:, None]
    normal = _parallel_transport_normals(path, tangents)
    binormal = np.cross(tangents, normal)
    phi = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    rings = (
        path[:, None, :]
        + radius
        * (
            np.cos(phi)[None, :, None] * normal[:, None, :]
            + np.sin(phi)[None, :, None] * binormal[:, None, :]
        )
    )
    return _rings_to_tube(rings, close_rings=True)


def _rings_to_tube(rings: np.ndarray, *, close_rings: bool) -> trimesh.Trimesh:
    ring_count, ring_size = rings.shape[:2]
    vertices = rings.reshape(-1, 3)
    faces: list[list[int]] = []
    for i in range(ring_count - 1):
        for j in range(ring_size):
            jn = (j + 1) % ring_size
            a = i * ring_size + j
            b = i * ring_size + jn
            c = (i + 1) * ring_size + jn
            d = (i + 1) * ring_size + j
            if close_rings:
                faces.append([a, b, c])
                faces.append([a, c, d])
            else:
                faces.append([a, d, c])
                faces.append([a, c, b])
    faces_np = np.asarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces_np, process=False)
    # Caps are added as fan triangles after the side surface.
    start_center = vertices[:ring_size].mean(axis=0)
    end_center = vertices[-ring_size:].mean(axis=0)
    start_index = len(vertices)
    end_index = start_index + 1
    vertices = np.vstack([vertices, start_center, end_center])
    cap_faces = []
    for j in range(ring_size):
        jn = (j + 1) % ring_size
        cap_faces.append([start_index, jn, j])
        cap_faces.append(
            [end_index, (ring_count - 1) * ring_size + j, (ring_count - 1) * ring_size + jn]
        )
    all_faces = np.vstack([faces_np, np.asarray(cap_faces, dtype=np.int64)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=all_faces, process=False)
    mesh.fix_normals()
    return mesh


def _parallel_transport_normals(path: np.ndarray, tangents: np.ndarray) -> np.ndarray:
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(seed, tangents[0]))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    normal = seed - np.dot(seed, tangents[0]) * tangents[0]
    normal /= np.linalg.norm(normal)
    normals = [normal]
    for index in range(1, len(path)):
        axis = np.cross(tangents[index - 1], tangents[index])
        axis_length = np.linalg.norm(axis)
        if axis_length > 1e-12:
            axis /= axis_length
            angle = np.arccos(np.clip(np.dot(tangents[index - 1], tangents[index]), -1, 1))
            normal = _rotate_about_axis(normal, axis, angle)
        normal = normal - np.dot(normal, tangents[index]) * tangents[index]
        normal /= np.linalg.norm(normal)
        normals.append(normal)
    return np.asarray(normals)


def _rotate_about_axis(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    return (
        vector * np.cos(angle)
        + np.cross(axis, vector) * np.sin(angle)
        + axis * np.dot(axis, vector) * (1.0 - np.cos(angle))
    )


def _catmull_rom(points: np.ndarray, subdivisions: int) -> np.ndarray:
    if len(points) < 2:
        return points
    padded = np.vstack([points[0], points, points[-1]])
    output = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1 : i + 3]
        for j in range(subdivisions):
            t = j / float(subdivisions)
            t2, t3 = t * t, t * t * t
            output.append(
                0.5
                * (
                    2 * p1
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
            )
    output.append(points[-1])
    return np.asarray(output)


def _apply_transform(mesh: trimesh.Trimesh, transform: dict) -> trimesh.Trimesh:
    position = np.asarray(transform.get("position", [0, 0, 0]), dtype=np.float64)
    rotation = np.asarray(
        transform.get("rotation_euler_deg", [0, 0, 0]), dtype=np.float64
    )
    scale = np.asarray(transform.get("scale", [1, 1, 1]), dtype=np.float64)
    matrix = (
        trimesh.transformations.translation_matrix(position)
        @ trimesh.transformations.euler_matrix(
            *np.deg2rad(rotation), axes="sxyz"
        )
        @ np.diag([scale[0], scale[1], scale[2], 1.0])
    )
    mesh = mesh.copy()
    mesh.apply_transform(matrix)
    return mesh


def build_part_mesh(part: PartNode) -> trimesh.Trimesh:
    from photara_forge.scene.radial_field import build_radial_field_solid
    from photara_forge.scene.lobed_solid import build_lobed_solid
    from photara_forge.scene.profile_sweep import build_profile_sweep
    builders = {
        "radial_field_solid": build_radial_field_solid,
        "profile_sweep": build_profile_sweep,
        "lobed_solid": build_lobed_solid,
        "fluted_bottle": build_fluted_bottle,
        "rounded_panel": build_rounded_panel,
        "tapered_leg": build_tapered_leg,
        "lathe": build_lathe_mesh,
        "torus_arc": build_torus_arc_mesh,
        "tube": build_tube_mesh,
        "curve_sweep": build_tube_mesh,
    }
    if part.semantic_type in {"mesh", "imported_mesh"}:
        mesh_path = part.parameters.get("mesh_path")
        if not mesh_path:
            raise ValueError(f"{part.id}.parameters.mesh_path is required")
        loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True)
        if not isinstance(loaded, trimesh.Trimesh):
            raise ValueError(f"could not load a triangle mesh from {mesh_path}")
        mesh = loaded.copy()
    elif part.semantic_type == "box":
        extents = part.parameters.get("extents", [1.0, 1.0, 1.0])
        mesh = trimesh.creation.box(extents=np.asarray(extents, dtype=np.float64))
    elif part.semantic_type == "cylinder":
        mesh = trimesh.creation.cylinder(
            radius=_positive(part.parameters.get("radius", 0.05), "radius"),
            height=_positive(part.parameters.get("height", 0.1), "height"),
            sections=int(part.parameters.get("sections", 32)),
        )
    elif part.semantic_type == "sphere":
        mesh = trimesh.creation.icosphere(
            subdivisions=int(part.parameters.get("subdivisions", 3)),
            radius=_positive(part.parameters.get("radius", 0.05), "radius"),
        )
    elif part.semantic_type in builders:
        mesh = builders[part.semantic_type](part.parameters)
    else:
        raise ValueError(f"unsupported semantic_type: {part.semantic_type}")
    return _apply_transform(mesh, part.transform)


def build_scene_meshes(scene: SceneGraph) -> dict[str, trimesh.Trimesh]:
    return {part_id: build_part_mesh(part) for part_id, part in scene.parts.items()}


def compose_scene_mesh(scene: SceneGraph) -> trimesh.Trimesh:
    meshes = list(build_scene_meshes(scene).values())
    if not meshes:
        raise ValueError("scene contains no parts")
    return trimesh.util.concatenate(meshes)


def scene_bounds(scene: SceneGraph) -> tuple[np.ndarray, np.ndarray]:
    meshes = build_scene_meshes(scene)
    if not meshes:
        raise ValueError("scene contains no parts")
    bounds = np.array([mesh.bounds for mesh in meshes.values()])
    return bounds[:, 0, :].min(axis=0), bounds[:, 1, :].max(axis=0)
