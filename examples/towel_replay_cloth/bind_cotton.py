"""Blender -b original.blend -P bind_cotton.py -- new.blend"""

from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cotton_yarn import make_yarn, unit


def attribute(mesh, name, kind, values):
    attr = mesh.attributes.new(name, kind, "POINT")
    field = "vector" if kind == "FLOAT_VECTOR" else "value"
    dtype = np.int32 if kind == "INT" else np.float32
    attr.data.foreach_set(field, np.asarray(values, dtype=dtype).ravel())


def build(scene, cloth):
    dg = bpy.context.evaluated_depsgraph_get()
    evaluated = cloth.evaluated_get(dg).data
    evaluated.calc_loop_triangles()
    tri = np.empty((len(evaluated.loop_triangles), 3), "i")
    evaluated.loop_triangles.foreach_get("vertices", tri.ravel())
    rest = np.empty((len(cloth.data.vertices), 3), "f")
    cloth.data.shape_keys.key_blocks[0].data.foreach_get("co", rest.ravel())
    a, b, c = rest[tri].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    cross = np.cross(ab, ac)
    area = np.linalg.norm(cross, axis=1) / 2
    normal = unit(cross)
    direction = np.array([1.0, 0.16, 0.0])
    direction = unit(direction - normal * (normal @ direction)[:, None])
    denom = np.maximum((cross**2).sum(1), 1e-20)
    u = (np.cross(direction, ac) * cross).sum(1) / denom
    v = (np.cross(ab, direction) * cross).sum(1) / denom
    rng = np.random.default_rng(3281)
    records = []
    for side in (-1, 1):
        counts = np.floor(area * 2200000 + rng.random(len(area))).astype(int)
        ids = np.repeat(np.arange(len(area)), counts)
        n = len(ids)
        k = np.arange(n) - np.repeat(counts.cumsum() - counts, counts)
        root = np.sqrt((k + rng.random(n)) / counts[ids])
        jitter = (
            k * 0.618033989
            + np.repeat(rng.random(len(area)), counts)
            + rng.random(n) * 0.13
        ) % 1
        weights = np.stack([1 - root, root * (1 - jitter), root * jitter], axis=1)
        x, y, z = np.einsum("ijk,ij->ik", rest[tri[ids]], weights).T
        theta = (
            rng.normal(0, 0.41, n)
            + 2 * np.sin(x * 1780 + np.sin(y * 830))
            + 1.4 * np.sin(y * 1610 + z * 1070)
        )
        size = rng.uniform([0.86, 0.88, 0.82], [1.16, 1.12, 1.20], (n, 3))
        patch = np.sin(x * 1040 + 1.6 * np.sin(y * 610) + z * 490) * np.cos(
            y * 850 + x * 490
        )
        size[:, :2] *= (1.18 + 0.16 * patch)[:, None]
        size[:, 2] *= 1 + 0.19 * patch
        records.append(
            (
                tri[ids],
                weights,
                np.column_stack((u[ids], v[ids], np.full(n, side))),
                np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n))),
                size,
            )
        )
    corners, weights, yarn_basis, twist, size = map(np.concatenate, zip(*records))
    yarn = make_yarn(scene, cloth, rng)
    mesh = bpy.data.meshes.new("Cotton surface bindings")
    mesh.vertices.add(len(weights))
    mesh.vertices.foreach_set(
        "co", np.einsum("ijk,ij->ik", rest[corners], weights).astype("f").ravel()
    )
    for i in range(3):
        attribute(mesh, f"corner{i}", "INT", corners[:, i])
    for name, values in [
        ("weights", weights),
        ("basis", yarn_basis),
        ("twist", twist),
        ("size", size),
    ]:
        attribute(mesh, name, "FLOAT_VECTOR", values)
    mesh.update()
    carrier = bpy.data.objects.new("毛巾 | 随布面变形的棉圈", mesh)
    scene.collection.objects.link(carrier)
    carrier.parent = cloth

    # Fixed triangulation matches the selected look even when a quad bends across its diagonal.
    neighbors = [[] for _ in rest]
    for face in tri:
        for i, vertex in enumerate(face):
            neighbors[vertex].append((face[(i + 1) % 3], face[(i + 2) % 3]))
    degree = max(map(len, neighbors))
    for j in range(degree):
        pairs = np.array(
            [ring[j] if j < len(ring) else (i, i) for i, ring in enumerate(neighbors)]
        )
        for k in range(2):
            attribute(cloth.data, f"cotton_ring_{j}_{k}", "INT", pairs[:, k])
    group = bpy.data.node_groups.new(
        "Cotton | Animated surface binding", "GeometryNodeTree"
    )
    for io in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    nodes = group.nodes

    def plug(node, key, source):
        if isinstance(source, bpy.types.NodeSocket):
            group.links.new(source, node.inputs[key])
        else:
            node.inputs[key].default_value = source

    def node(kind, inputs=(), **props):
        item = nodes.new(kind)
        for key, val in props.items():
            setattr(item, key, val)
        for key, val in inputs:
            plug(item, key, val)
        return item

    def obj(target, space="ORIGINAL"):
        return node(
            "GeometryNodeObjectInfo", [("Object", target)], transform_space=space
        ).outputs["Geometry"]

    def attr(name, kind="FLOAT_VECTOR"):
        return node(
            "GeometryNodeInputNamedAttribute", [("Name", name)], data_type=kind
        ).outputs["Attribute"]

    def vec(op, first, second=None):
        args = [(0, first)]
        if second is not None:
            args.append(("Scale" if op == "SCALE" else 1, second))
        return node("ShaderNodeVectorMath", args, operation=op).outputs[
            "Value" if op == "DOT_PRODUCT" else "Vector"
        ]

    def math(op, *args):
        return node("ShaderNodeMath", list(enumerate(args)), operation=op).outputs[0]

    def sample(geo, field, index, kind="FLOAT_VECTOR"):
        return node(
            "GeometryNodeSampleIndex",
            [("Geometry", geo), ("Value", field), ("Index", index)],
            data_type=kind,
            domain="POINT",
        ).outputs["Value"]

    def store(geo, name, kind, value, selection=True):
        return node(
            "GeometryNodeStoreNamedAttribute",
            [
                ("Geometry", geo),
                ("Name", name),
                ("Value", value),
                ("Selection", selection),
            ],
            data_type=kind,
            domain="POINT",
        ).outputs[0]

    surface = obj(cloth)
    pos = node("GeometryNodeInputPosition").outputs[0]
    summed = None
    for j in range(degree):
        edges = [
            vec(
                "SUBTRACT",
                sample(surface, pos, attr(f"cotton_ring_{j}_{k}", "INT")),
                pos,
            )
            for k in range(2)
        ]
        cross = vec("CROSS_PRODUCT", *edges)
        summed = cross if summed is None else vec("ADD", summed, cross)
    field = store(surface, "cotton_normal", "FLOAT_VECTOR", vec("NORMALIZE", summed))
    fingers = node("GeometryNodeJoinGeometry")
    for suffix in ("1", "2"):
        plug(
            fingers,
            "Geometry",
            obj(
                scene.objects["G1_visual::right_dex1_finger_link_" + suffix], "RELATIVE"
            ),
        )
    jaws = fingers.outputs[0]
    bounds = node("GeometryNodeBoundBox", [("Geometry", jaws)])
    outside = vec(
        "MAXIMUM",
        vec("SUBTRACT", bounds.outputs["Min"], pos),
        vec("SUBTRACT", pos, bounds.outputs["Max"]),
    )
    near = math(
        "LESS_THAN",
        vec(
            "DOT_PRODUCT",
            vec("MAXIMUM", outside, (0, 0, 0)),
            vec("MAXIMUM", outside, (0, 0, 0)),
        ),
        0.12**2,
    )
    distance = node(
        "GeometryNodeProximity", [("Target", jaws)], target_element="FACES"
    ).outputs["Distance"]
    field = store(field, "cotton_gap", "FLOAT", 0.12)
    field = store(field, "cotton_gap", "FLOAT", distance, near)
    indices = [attr(f"corner{i}", "INT") for i in range(3)]
    w = node("ShaderNodeSeparateXYZ", [(0, attr("weights"))]).outputs

    def interpolate(values):
        terms = [vec("SCALE", value, w[i]) for i, value in enumerate(values)]
        return vec("ADD", vec("ADD", terms[0], terms[1]), terms[2])

    points = [sample(field, pos, i) for i in indices]
    root = interpolate(points)
    e1, e2 = [vec("SUBTRACT", p, points[0]) for p in points[1:]]
    face = vec("NORMALIZE", vec("CROSS_PRODUCT", e1, e2))
    smooth = interpolate([sample(field, attr("cotton_normal"), i) for i in indices])
    basis = node("ShaderNodeSeparateXYZ", [(0, attr("basis"))]).outputs
    n = vec(
        "SCALE",
        vec(
            "NORMALIZE",
            vec("ADD", vec("SCALE", face, 0.35), vec("SCALE", smooth, 0.65)),
        ),
        basis[2],
    )
    t = vec(
        "NORMALIZE", vec("ADD", vec("SCALE", e1, basis[0]), vec("SCALE", e2, basis[1]))
    )
    x = vec("NORMALIZE", vec("SUBTRACT", t, vec("SCALE", n, vec("DOT_PRODUCT", t, n))))
    twist = node("ShaderNodeSeparateXYZ", [(0, attr("twist"))]).outputs
    x = vec(
        "ADD",
        vec("SCALE", x, twist[0]),
        vec("SCALE", vec("CROSS_PRODUCT", n, x), twist[1]),
    )
    rotation = node(
        "FunctionNodeAxesToRotation",
        [("Primary Axis", n), ("Secondary Axis", x)],
        primary_axis="Z",
        secondary_axis="X",
    ).outputs[0]
    gaps = [
        math(
            "MULTIPLY", sample(field, attr("cotton_gap", "FLOAT"), index, "FLOAT"), w[i]
        )
        for i, index in enumerate(indices)
    ]
    gap = math("ADD", math("ADD", *gaps[:2]), gaps[2])
    recovery = node(
        "ShaderNodeMapRange",
        [("Value", gap), ("From Min", 0.00015), ("From Max", 0.00915)],
        interpolation_type="SMOOTHSTEP",
        clamp=True,
    ).outputs[0]
    delta = math("DIVIDE", math("SUBTRACT", gap, 0.012), 0.011)
    halo = math("EXPONENT", math("MULTIPLY", math("MULTIPLY", delta, delta), -1))
    loft = math(
        "ADD",
        0.16,
        math("MULTIPLY", recovery, math("ADD", 1.02, math("MULTIPLY", 0.94, halo))),
    )
    scale = vec(
        "MULTIPLY",
        attr("size"),
        node("ShaderNodeCombineXYZ", [(0, 1), (1, 1), (2, loft)]).outputs[0],
    )
    roots = node(
        "GeometryNodeSetPosition",
        [("Geometry", node("NodeGroupInput").outputs[0]), ("Position", root)],
    ).outputs[0]
    instances = node(
        "GeometryNodeInstanceOnPoints",
        [
            ("Points", roots),
            ("Instance", obj(yarn)),
            ("Rotation", rotation),
            ("Scale", scale),
        ],
    ).outputs[0]
    node("NodeGroupOutput", [(0, instances)])
    columns = {}
    for item in nodes:
        depth = (
            max(
                (
                    link.from_node.location.x
                    for socket in item.inputs
                    for link in socket.links
                ),
                default=-230,
            )
            + 230
        )
        item.location = (depth, -300 * columns.get(depth, 0))
        columns[depth] = columns.get(depth, 0) + 1
    carrier.modifiers.new("Surface-bound cotton", "NODES").node_group = group
    print("Bound cotton loops:", len(weights), flush=True)


if __name__ == "__main__":
    dest = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    if dest.exists():
        raise FileExistsError(dest)
    scene = bpy.context.scene
    frame = scene.frame_current
    scene.frame_set(3080)
    build(scene, scene.objects["求解毛巾 | 连续织物"])
    from static_cotton import install
    install(scene)
    scene.frame_set(frame)
    bpy.ops.wm.save_as_mainfile(filepath=str(dest))
