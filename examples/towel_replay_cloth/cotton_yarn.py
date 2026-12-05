"""Build the selected cotton yarn prototype and its matching cloth material."""

import bpy
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-14)


def make_yarn(s, cloth, rng):
    # Loosely spun plies and loose staple ends on a flattened asymmetric bow.
    ang = np.linspace(0, np.pi, 20)
    lift = np.sin(ang)
    center = np.stack(
        [
            0.00040 * np.cos(ang) + 0.00036 * lift**2,
            0.00066 * lift**1.2 + 0.00018 * np.sin(2 * ang),
            0.00122 * lift**0.85 - 0.00010 + 0.00014 * np.sin(2 * ang),
        ],
        axis=1,
    )
    T = unit(np.gradient(center, axis=0))
    B = unit(np.cross(T, np.tile([0, 1, 0], (len(T), 1))))
    S = np.cross(T, B)
    verts = []
    faces = []

    def tube(path, radii, sides):
        tangent = unit(np.gradient(path, axis=0))
        u = unit(np.cross(tangent, np.tile([0.15, 0.95, 0.25], (len(path), 1))))
        v = np.cross(tangent, u)
        phase = np.arange(sides) * 2 * np.pi / sides
        start = len(verts)
        verts.extend(
            (
                path[:, None, :]
                + np.asarray(radii)[:, None, None]
                * (
                    u[:, None, :] * np.cos(phase)[None, :, None]
                    + v[:, None, :] * np.sin(phase)[None, :, None]
                )
            )
            .reshape(-1, 3)
            .tolist()
        )
        for i in range(len(path) - 1):
            for k in range(sides):
                faces.append(
                    (
                        start + i * sides + k,
                        start + (i + 1) * sides + k,
                        start + (i + 1) * sides + (k + 1) % sides,
                        start + i * sides + (k + 1) % sides,
                    )
                )

    for k in range(3):
        phase = ang * 2.8 + k * 2 * np.pi / 3
        tube(
            center
            + 0.000071 * (B * np.cos(phase)[:, None] + S * np.sin(phase)[:, None]),
            0.000092 * (1 + 0.13 * np.sin(ang * 3 + k)),
            6,
        )
    for k in range(34):
        idx = rng.integers(2, 15)
        ph = rng.uniform(0, 2 * np.pi)
        reach = rng.uniform(0.00021, 0.00057)
        tt = np.linspace(0, 1, 6)
        jj = idx + np.arange(6)
        radial = (
            B[jj] * np.cos(ph + tt * 0.65)[:, None]
            + S[jj] * np.sin(ph + tt * 0.65)[:, None]
        )
        tube(
            center[jj]
            + radial * (0.00009 + reach * np.sin(tt * 2.4))[:, None]
            + T[jj] * (0.00021 * tt**2)[:, None],
            0.000019 * (1 - 0.88 * tt),
            4,
        )
    # Loose fibres arch out of the spun core and soften the silhouette of each tuft.
    for k in range(26):
        idx = rng.integers(2, 12)
        tt = np.linspace(0, 1, 9)
        jj = idx + np.arange(9)
        phase = rng.uniform(0, 2 * np.pi) + tt * rng.uniform(-1.6, 1.6)
        radial = B[jj] * np.cos(phase)[:, None] + S[jj] * np.sin(phase)[:, None]
        path = (
            center[jj]
            + radial
            * (0.000105 + rng.uniform(0.00023, 0.00053) * np.sin(np.pi * tt * 0.76))[
                :, None
            ]
            + T[jj] * (0.00022 * tt)[:, None]
        )
        tube(path, 0.000014 * (1 - 0.85 * tt), 4)
    mesh = bpy.data.meshes.new("松捻短棉圈")
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    loop = bpy.data.objects.new("低伏棉圈", mesh)
    s.collection.objects.link(loop)
    loop.location = (0, 0, -20)
    mat = bpy.data.materials.new("棉纱漫反射")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (0.815, 0.782, 0.735, 1)
    bs.inputs["Roughness"].default_value = 0.98
    bs.inputs["Sheen Weight"].default_value = 0.48
    bs.inputs["Specular IOR Level"].default_value = 0.12
    nt = mat.node_tree
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    tr.inputs[0].default_value = (0.83, 0.795, 0.74, 1)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.29
    nt.links.new(bs.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes.get("Material Output").inputs["Surface"])
    mesh.materials.append(mat)
    # The geometry represents bundles: let light pass through the gaps within each bundle.
    shadow = nt.nodes.new("ShaderNodeLightPath")
    porosity = nt.nodes.new("ShaderNodeMath")
    porosity.operation = "MULTIPLY"
    porosity.inputs[1].default_value = 0.69
    nt.links.new(shadow.outputs["Is Shadow Ray"], porosity.inputs[0])
    shadow_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(porosity.outputs[0], shadow_mix.inputs[0])
    nt.links.new(mix.outputs[0], shadow_mix.inputs[1])
    nt.links.new(
        nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], shadow_mix.inputs[2]
    )
    nt.links.new(
        shadow_mix.outputs[0], nt.nodes.get("Material Output").inputs["Surface"]
    )
    base_mat = cloth.active_material.copy()
    cloth.data.materials[0] = base_mat
    pr = next(n for n in base_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    col = pr.inputs["Base Color"]
    if not col.is_linked or col.links[0].from_node.type != "VALTORGB":
        raise ValueError("Expected a color ramp on the original cloth material")
    ramp = col.links[0].from_node.color_ramp
    ramp.elements[0].color = (0.61, 0.575, 0.53, 1)
    ramp.elements[-1].color = (0.80, 0.75, 0.67, 1)
    return loop
